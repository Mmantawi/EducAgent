from collections import deque

from eduagent_kg.ontology import KNOWLEDGE_RELATIONSHIPS, LEARNING_NODES, SYMMETRIC_RELATIONSHIPS
from eduagent_kg.schemas.enums import NodeType, RelationshipType, ReviewStatus
from eduagent_kg.schemas.graph import CanonicalGraph
from eduagent_kg.schemas.queries import (
    ConceptDetail, ConceptSummary, ExerciseSummary, ImportStatistics, RelationshipPathItem,
)
from eduagent_kg.validation import GraphValidator

from .search import rank
from .service import APPROVED_ONLY, GraphQueryRepository, approved_description


class InMemoryGraphRepository(GraphQueryRepository):
    """Graph repository held in memory; runs the same traversals as Neo4j. Used by tests and
    for querying a canonical-graph JSON file without a database."""

    def __init__(self) -> None:
        self.nodes = {}
        self.edges = {}
        self.edge_graph_ids = {}

    def import_graph(self, graph: CanonicalGraph, *, include_unreviewed: bool = False) -> ImportStatistics:
        """Mirror of ``Neo4jGraphStore.import_graph``: approved links and descriptions only,
        unless previewing."""
        report = GraphValidator().validate(graph)
        if not report.is_valid:
            raise ValueError("Canonical graph is invalid: " + ", ".join(i.code for i in report.issues))
        self.nodes.update({
            node.canonical_id: node.model_copy(
                deep=True, update={} if include_unreviewed else {"description": _description(node)},
            ) for node in graph.nodes
        })
        approved = [edge for edge in graph.relationships if edge.review_status == ReviewStatus.APPROVED]
        if any(not edge.review_history for edge in approved):
            raise ValueError("Approved relationships require review history")
        imported = (list(graph.relationships) + list(graph.candidate_relationships)
                    if include_unreviewed else approved)
        imported_ids = {edge.canonical_id for edge in imported}
        for edge_id in [
            edge_id for edge_id, graph_id in self.edge_graph_ids.items()
            if graph_id == graph.graph_id and edge_id not in imported_ids
        ]:
            self.edges.pop(edge_id, None)
            self.edge_graph_ids.pop(edge_id, None)
        self.edges.update({edge.canonical_id: edge.model_copy(deep=True) for edge in imported})
        self.edge_graph_ids.update({edge.canonical_id: graph.graph_id for edge in imported})
        return ImportStatistics(
            graph_id=graph.graph_id, nodes_submitted=len(graph.nodes),
            approved_relationships_submitted=len(approved),
            relationships_excluded=(
                len(graph.relationships) + len(graph.candidate_relationships) - len(imported)
            ),
        )

    def search_concepts(self, query, subject, grade, limit):
        candidates = [
            node for node in self.nodes.values()
            if node.node_type in LEARNING_NODES
            and (subject is None or node.subject == subject)
            and (grade is None or node.grade == grade)
        ]
        found = rank(query, candidates, limit, key=lambda n: (n.name, n.aliases, _description(n)))
        return [_summary(node) for node in found]

    def get_concept(self, concept_id):
        node = self._learning_node(concept_id)
        if node is None:
            return None
        return ConceptDetail(
            **_summary(node).model_dump(), original_language=node.original_language,
            sources=node.provenance,
        )

    def get_concepts_for_sections(self, section_ids):
        found = {}
        for edge in self._edges(APPROVED_ONLY, {RelationshipType.SUPPORTED_BY}):
            node = self._learning_node(edge.source_canonical_id)
            section = self.nodes.get(edge.target_canonical_id)
            section_id = section.attributes.get("section_id") if section else None
            if node is not None and section_id in section_ids:
                found.setdefault(section_id, []).append(node)
        return {
            section_id: [_summary(node) for node in sorted(nodes, key=lambda n: n.name)]
            for section_id, nodes in found.items()
        }

    def get_prerequisites(self, concept_id, max_depth, statuses):
        if self._learning_node(concept_id) is None:
            return []
        incoming = {}
        for edge in self._edges(statuses, {RelationshipType.PREREQUISITE_FOR}):
            incoming.setdefault(edge.target_canonical_id, []).append(edge)
        results = {}
        queue = deque([(concept_id, 0, [])])
        best_depth = {concept_id: 0}
        while queue:
            current, depth, path = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in incoming.get(current, []):
                source = edge.source_canonical_id
                if source == concept_id:  # unreviewed links can form a loop
                    continue
                next_path = [edge, *path]
                if source not in results or len(next_path) < results[source].depth:
                    results[source] = _path_item(
                        self.nodes[source], next_path, "prerequisite_to_concept"
                    )
                if source not in best_depth or len(next_path) < best_depth[source]:
                    best_depth[source] = len(next_path)
                    queue.append((source, len(next_path), next_path))
        return sorted(results.values(), key=lambda item: (item.depth, item.concept.name))

    def get_dependents(self, concept_id, statuses):
        return sorted([
            _path_item(self.nodes[edge.target_canonical_id], [edge], "concept_to_dependent")
            for edge in self._edges(statuses, {RelationshipType.PREREQUISITE_FOR})
            if edge.source_canonical_id == concept_id
        ], key=lambda item: item.concept.name)

    def get_related_concepts(self, concept_id, statuses):
        found = {}
        for edge in self._edges(statuses, KNOWLEDGE_RELATIONSHIPS):
            if edge.source_canonical_id == concept_id:
                other, direction = edge.target_canonical_id, "outgoing"
            elif edge.target_canonical_id == concept_id:
                other, direction = edge.source_canonical_id, "incoming"
            else:
                continue
            if edge.relationship_type in SYMMETRIC_RELATIONSHIPS:
                direction = "undirected"
            node = self._learning_node(other)
            if node is not None:
                found[(other, edge.relationship_type)] = _path_item(node, [edge], direction)
        return sorted(found.values(), key=lambda item: (item.relationship_type, item.concept.name))

    def get_exercises(self, concept_id, statuses):
        results = []
        for edge in self._edges(statuses, {RelationshipType.ASSESSES}):
            if edge.target_canonical_id != concept_id:
                continue
            node = self.nodes.get(edge.source_canonical_id)
            if not node or node.node_type != NodeType.EXERCISE:
                continue
            results.append(ExerciseSummary(
                exercise_id=node.canonical_id, name=node.name, description=_description(node),
                subject=node.subject, grade=node.grade, relationship_id=edge.canonical_id,
                provenance=edge.provenance,
            ))
        return sorted(results, key=lambda item: item.name)

    def get_concept_sources(self, concept_id):
        node = self._learning_node(concept_id)
        return list(node.provenance) if node else []

    def _learning_node(self, concept_id):
        node = self.nodes.get(concept_id)
        return node if node and node.node_type in LEARNING_NODES else None

    def _edges(self, statuses, types):
        return [
            edge for edge in self.edges.values()
            if edge.relationship_type in types and edge.review_status.value in statuses
        ]


def _description(node) -> str | None:
    return approved_description(node.description, node.review_status.value)


def _summary(node) -> ConceptSummary:
    return ConceptSummary(
        concept_id=node.canonical_id, node_type=node.node_type, name=node.name,
        aliases=node.aliases, description=_description(node), subject=node.subject,
        grade=node.grade,
    )


def _path_item(node, path, direction) -> RelationshipPathItem:
    return RelationshipPathItem(
        concept=_summary(node), depth=len(path), relationship_type=path[0].relationship_type,
        direction=direction, relationship_ids=[edge.canonical_id for edge in path],
        description=path[0].description if len(path) == 1 else None,
        approved=all(edge.review_status == ReviewStatus.APPROVED for edge in path),
        provenance=list({
            item.source_ref_id: item for edge in path for item in edge.provenance
        }.values()),
    )
