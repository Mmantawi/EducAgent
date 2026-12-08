import json

from eduagent_kg.ontology import KNOWLEDGE_RELATIONSHIPS, SYMMETRIC_RELATIONSHIPS
from eduagent_kg.schemas.enums import NodeType, RelationshipType
from eduagent_kg.schemas.provenance import SourceReference
from eduagent_kg.schemas.queries import (
    ConceptDetail, ConceptSummary, ExerciseSummary, RelationshipPathItem,
)

from .search import rank
from .service import GraphQueryRepository, approved_description

LEARNING = "(n:Concept OR n:Skill)"


def _learning(var: str) -> str:
    return LEARNING.replace("n:", f"{var}:")


class Neo4jGraphQueryRepository(GraphQueryRepository):
    def __init__(self, driver, *, database: str = "neo4j") -> None:
        self.driver = driver
        self.database = database

    def search_concepts(self, query, subject, grade, limit):
        # shortcut: ranks in Python over every learning node of the subject/grade. Fine for a few
        # thousand nodes; move to a Neo4j full-text index if one subject/grade grows past that.
        records = self._run(f"""
            MATCH (c:Entity)
            WHERE {_learning('c')}
              AND ($subject IS NULL OR c.subject = $subject)
              AND ($grade IS NULL OR c.grade = $grade)
            RETURN c
        """, subject=subject, grade=grade)
        nodes = [_data(record)["c"] for record in records]
        found = rank(query, nodes, limit, key=lambda n: (
            n.get("name") or "", list(n.get("aliases") or []), _description(n),
        ))
        return [_concept_summary(node) for node in found]

    def get_concept(self, concept_id):
        records = self._run(f"""
            MATCH (c:Entity {{canonical_id: $concept_id}})
            WHERE {_learning('c')}
            RETURN c
        """, concept_id=concept_id)
        if not records:
            return None
        node = _data(records[0])["c"]
        return ConceptDetail(
            **_concept_summary(node).model_dump(),
            original_language=node.get("original_language", "en"),
            sources=_provenance(node.get("provenance_json")),
        )

    def get_concepts_for_sections(self, section_ids):
        # SUPPORTED_BY comes from the textbook layout and is approved automatically, so this
        # works without the preview import.
        records = self._run(f"""
            MATCH (c:Entity)-[r:SUPPORTED_BY]->(s:SourceSection)
            WHERE s.section_id IN $section_ids AND r.review_status = 'approved'
              AND {_learning('c')}
            RETURN DISTINCT s.section_id AS section_id, c
            ORDER BY section_id, c.name
        """, section_ids=list(section_ids))
        found = {}
        for record in records:
            data = _data(record)
            found.setdefault(data["section_id"], []).append(_concept_summary(data["c"]))
        return found

    def get_prerequisites(self, concept_id, max_depth, statuses):
        # max_depth is validated as an integer in GraphQueryService; Cypher ranges cannot be parameters.
        records = self._run(f"""
            MATCH p=(pre:Entity)-[:PREREQUISITE_FOR*1..{max_depth}]->
                    (c:Entity {{canonical_id: $concept_id}})
            WHERE {_learning('pre')} AND {_learning('c')}
              AND pre <> c  // unreviewed links can form a loop
              AND all(r IN relationships(p) WHERE r.review_status IN $statuses)
            RETURN pre, length(p) AS depth,
                   [r IN relationships(p) | r.canonical_id] AS relationship_ids,
                   [r IN relationships(p) | r.review_status] AS review_statuses,
                   [r IN relationships(p) | r.description] AS descriptions,
                   [r IN relationships(p) | r.provenance_json] AS provenance_jsons
            ORDER BY depth, pre.name
        """, concept_id=concept_id, statuses=list(statuses))
        results = {}
        for record in records:
            data = _data(record)
            concept = _concept_summary(data["pre"])
            if concept.concept_id in results:  # rows are depth-ordered: keep the shortest path
                continue
            results[concept.concept_id] = RelationshipPathItem(
                concept=concept, depth=data["depth"],
                relationship_type=RelationshipType.PREREQUISITE_FOR,
                direction="prerequisite_to_concept", relationship_ids=data["relationship_ids"],
                description=data["descriptions"][0] if data["depth"] == 1 else None,
                approved=all(status == "approved" for status in data["review_statuses"]),
                provenance=_provenance_many(data["provenance_jsons"]),
            )
        return list(results.values())

    def get_dependents(self, concept_id, statuses):
        records = self._run(f"""
            MATCH (c:Entity {{canonical_id: $concept_id}})
                  -[r:PREREQUISITE_FOR]->(other:Entity)
            WHERE {_learning('other')} AND r.review_status IN $statuses
            RETURN other, r, 'concept_to_dependent' AS direction
            ORDER BY other.name
        """, concept_id=concept_id, statuses=list(statuses))
        return [_path_item(_data(record)) for record in records]

    def get_related_concepts(self, concept_id, statuses):
        records = self._run(f"""
            MATCH (c:Entity {{canonical_id: $concept_id}})-[r]-(other:Entity)
            WHERE type(r) IN $types AND r.review_status IN $statuses AND {_learning('other')}
            RETURN DISTINCT other, r,
                   CASE WHEN type(r) IN $symmetric THEN 'undirected'
                        WHEN startNode(r) = c THEN 'outgoing' ELSE 'incoming' END AS direction
            ORDER BY type(r), other.name
        """, concept_id=concept_id, statuses=list(statuses),
             types=sorted(t.value for t in KNOWLEDGE_RELATIONSHIPS),
             symmetric=sorted(t.value for t in SYMMETRIC_RELATIONSHIPS))
        return [_path_item(_data(record)) for record in records]

    def get_exercises(self, concept_id, statuses):
        records = self._run("""
            MATCH (exercise:Entity:Exercise)-[r:ASSESSES]->
                  (c:Entity {canonical_id: $concept_id})
            WHERE r.review_status IN $statuses
            RETURN exercise, r
            ORDER BY exercise.name
        """, concept_id=concept_id, statuses=list(statuses))
        return [ExerciseSummary(
            exercise_id=data["exercise"].get("canonical_id"),
            name=data["exercise"].get("name"),
            description=_description(data["exercise"]),
            subject=data["exercise"].get("subject"), grade=data["exercise"].get("grade"),
            relationship_id=data["r"].get("canonical_id"),
            provenance=_provenance(data["r"].get("provenance_json")),
        ) for record in records for data in [_data(record)]]

    def get_concept_sources(self, concept_id):
        records = self._run(f"""
            MATCH (c:Entity {{canonical_id: $concept_id}})
            WHERE {_learning('c')}
            RETURN c.provenance_json AS provenance_json
        """, concept_id=concept_id)
        return _provenance(_data(records[0])["provenance_json"]) if records else []

    def _run(self, query: str, **parameters):
        result = self.driver.execute_query(query, database_=self.database, **parameters)
        return result.records


def _data(record):
    # Not record.data(): it turns relationships into tuples and loses their type and properties.
    return dict(record.items())


def _description(node) -> str | None:
    return approved_description(node.get("description"), node.get("review_status"))


def _concept_summary(node) -> ConceptSummary:
    return ConceptSummary(
        concept_id=node.get("canonical_id"), node_type=NodeType(node.get("node_type", "Concept")),
        name=node.get("name"), aliases=list(node.get("aliases") or []),
        description=_description(node), subject=node.get("subject"), grade=node.get("grade"),
    )


def _path_item(data) -> RelationshipPathItem:
    relationship = data["r"]
    return RelationshipPathItem(
        concept=_concept_summary(data["other"]), depth=1,
        relationship_type=RelationshipType(relationship.type), direction=data["direction"],
        relationship_ids=[relationship.get("canonical_id")],
        description=relationship.get("description"),
        approved=relationship.get("review_status") == "approved",
        provenance=_provenance(relationship.get("provenance_json")),
    )


def _provenance(value: str | None) -> list[SourceReference]:
    if not value:
        return []
    return [SourceReference.model_validate(item) for item in json.loads(value)]


def _provenance_many(values: list[str]) -> list[SourceReference]:
    unique = {}
    for value in values:
        for item in _provenance(value):
            unique[item.source_ref_id] = item
    return list(unique.values())
