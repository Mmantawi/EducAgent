import unittest
from types import SimpleNamespace

from neo4j import Record
from neo4j.graph import Graph, Node

from eduagent_kg.queries import (
    GraphQueryService, InMemoryGraphRepository, Neo4jGraphQueryRepository,
    build_tutor_graph_context,
)
from eduagent_kg.queries.query_cli import build_parser, run
from eduagent_kg.queries.search import match_score, rank
from eduagent_kg.resolution.merger import HierarchicalGraphMerger
from eduagent_kg.schemas.enums import DecisionType, NodeType, RelationshipType, ReviewStatus
from eduagent_kg.schemas.extraction import ExtractedEntity, ExtractedRelationship, GraphFragment
from eduagent_kg.schemas.review import ReviewDecision

from test_merge import _metadata, _source, _textbook

C, S = NodeType.CONCEPT, NodeType.SKILL
ENTITIES = {
    "add": ("Addition", C, "Putting numbers together."),
    "sub": ("Subtraction", C, "Taking one number away from another."),
    "regroup": ("Regroup in subtraction", S, "Borrow a ten when the top digit is smaller."),
    "vertical": ("Vertical subtraction", S, "Subtract numbers written in columns."),
    "difference": ("Difference", C, "The result of a subtraction."),
}
# (local id, type, source, target)
LINKS = [
    ("r1", RelationshipType.PREREQUISITE_FOR, "add", "sub"),
    ("r2", RelationshipType.PREREQUISITE_FOR, "sub", "vertical"),
    ("r3", RelationshipType.COMPONENT_OF, "regroup", "vertical"),
    ("r4", RelationshipType.USES, "vertical", "difference"),
    ("r5", RelationshipType.INVERSE_OF, "add", "sub"),
]


def _graph(approve: set[str]):
    """Merged graph where links named in ``approve`` (by local id) are human-approved."""
    def entity(local_id):
        name, node_type, description = ENTITIES[local_id]
        return ExtractedEntity(local_id=local_id, node_type=node_type, name=name,
                               description=description, aliases=[],
                               provenance=[_source("s1")], extraction=_metadata())

    fragment = GraphFragment(
        fragment_id="fragment:s1", document_id="doc", book_id="book", section_id="s1",
        entities=[entity(local_id) for local_id in ENTITIES] + [ExtractedEntity(
            local_id="section", node_type=NodeType.SOURCE_SECTION, name="Lesson s1",
            description=None, aliases=[], attributes={"section_id": "s1"},
            provenance=[_source("s1")], extraction=_metadata(),
        )],
        # The assembler links every concept and skill to its section like this.
        relationships=[ExtractedRelationship(
            local_id=f"supported:{local_id}", relationship_type=RelationshipType.SUPPORTED_BY,
            source_local_id=local_id, target_local_id="section",
            source_type=ENTITIES[local_id][1], target_type=NodeType.SOURCE_SECTION,
            provenance=[_source("s1")], extraction=_metadata(),
        ) for local_id in ENTITIES] + [ExtractedRelationship(
            local_id=local_id, relationship_type=kind, source_local_id=source,
            target_local_id=target, source_type=ENTITIES[source][1],
            target_type=ENTITIES[target][1], provenance=[_source("s1")], extraction=_metadata(),
            description=f"{source} {kind.value} {target}",
        ) for local_id, kind, source, target in LINKS],
    )
    graph, _, _ = HierarchicalGraphMerger().merge([fragment], _textbook())
    approved_descriptions = {
        f"{source} {kind.value} {target}" for local_id, kind, source, target in LINKS
        if local_id in approve
    }
    relationships = []
    for edge in graph.relationships:
        if edge.description in approved_descriptions:
            edge = edge.model_copy(update={
                "review_status": ReviewStatus.APPROVED,
                "review_history": [ReviewDecision(target_id=edge.canonical_id, reviewer_id="t",
                                                  decision=DecisionType.APPROVE, reason="ok")],
            })
        relationships.append(edge)
    return graph.model_copy(update={"relationships": relationships})


def _service(approve=frozenset(), include_unreviewed=False):
    repository = InMemoryGraphRepository()
    repository.import_graph(_graph(set(approve)), include_unreviewed=include_unreviewed)
    return GraphQueryService(repository)


def _id(service, name):
    return service.search_concepts(name, limit=1).results[0].concept_id


class SearchTest(unittest.TestCase):
    def test_finds_skills_by_words_not_just_exact_name(self):
        service = _service()
        results = service.search_concepts("how do I subtract with regrouping").results
        self.assertEqual(results[0].name, "Regroup in subtraction")
        self.assertEqual(results[0].node_type, NodeType.SKILL)

    def test_exact_name_ranks_first(self):
        names = [r.name for r in _service().search_concepts("subtraction").results]
        self.assertEqual(names[0], "Subtraction")
        self.assertIn("Vertical subtraction", names)

    def test_unrelated_text_matches_nothing(self):
        self.assertEqual(_service().search_concepts("photosynthesis").results, [])
        self.assertEqual(match_score("the of", "Addition", [], None), 0)


class ReviewFilterTest(unittest.TestCase):
    def test_default_follows_only_approved_links(self):
        service = _service(approve={"r1"})
        sub = _id(service, "Subtraction")
        prerequisites = service.get_prerequisites(sub).prerequisites
        self.assertEqual([p.concept.name for p in prerequisites], ["Addition"])
        self.assertTrue(prerequisites[0].approved)
        self.assertEqual(service.get_dependents(sub).dependents, [])

    def test_preview_follows_unreviewed_links_and_flags_them(self):
        service = _service(approve={"r1"}, include_unreviewed=True)
        vertical = _id(service, "Vertical subtraction")
        items = service.get_prerequisites(
            vertical, max_depth=2, include_unreviewed=True
        ).prerequisites
        self.assertEqual([(p.concept.name, p.depth) for p in items],
                         [("Subtraction", 1), ("Addition", 2)])
        self.assertFalse(items[1].approved)  # path mixes approved r1 and unreviewed r2
        self.assertIsNone(items[1].description)
        # The same repository, asked without the preview switch, stays approved-only.
        self.assertEqual(service.get_prerequisites(vertical).prerequisites, [])


class DescriptionFilterTest(unittest.TestCase):
    def _everything_shown(self, graph, preview):
        repository = InMemoryGraphRepository()
        repository.import_graph(graph, include_unreviewed=preview)
        service = GraphQueryService(repository)
        sub = _id(service, "Subtraction")
        context = [
            build_tutor_graph_context(service, "Subtraction", include_unreviewed=preview, **sections)
            for sections in ({}, {"section_ids": ["s1"]})
        ]
        return repository, " ".join(item.model_dump_json() for item in (
            service.search_concepts("subtraction"), service.get_concept(sub), *context,
            *service.get_concepts_for_sections(["s1"])["s1"],
            service.get_prerequisites(sub, 3, include_unreviewed=preview),
            service.get_dependents(sub, include_unreviewed=preview),
            service.get_related_concepts(sub, include_unreviewed=preview),
        ))

    def test_only_approved_descriptions_are_shown_even_in_a_preview(self):
        graph = _graph({local_id for local_id, *_ in LINKS})
        for name, _, text in ENTITIES.values():
            for status in ReviewStatus:
                nodes = [n.model_copy(update={"review_status": status}) if n.name == name else n
                         for n in graph.nodes]
                for preview in (False, True):
                    with self.subTest(name=name, status=status, preview=preview):
                        repository, shown = self._everything_shown(
                            graph.model_copy(update={"nodes": nodes}), preview)
                        approved = status == ReviewStatus.APPROVED
                        if name == "Subtraction" or not approved:
                            self.assertEqual(text in shown, approved)
                        for _, _, other in ENTITIES.values():
                            if other != text:
                                self.assertNotIn(other, shown)
                        stored = {n.name: n.description for n in repository.nodes.values()}
                        self.assertEqual(stored[name], text if approved or preview else None)

    def test_unapproved_descriptions_do_not_affect_search(self):
        question = "borrow a ten when the top digit is smaller"
        graph = _graph(set())
        for preview in (False, True):
            repository = InMemoryGraphRepository()
            repository.import_graph(graph, include_unreviewed=preview)
            self.assertEqual(GraphQueryService(repository).search_concepts(question).results, [])
        for node in graph.nodes:
            node.review_status = ReviewStatus.APPROVED
        repository.import_graph(graph)
        self.assertEqual(GraphQueryService(repository).search_concepts(question).results[0].name,
                         "Regroup in subtraction")


class PrerequisiteLoopTest(unittest.TestCase):
    def test_a_concept_is_never_its_own_prerequisite(self):
        # Seen in the grade 3 graph: two unreviewed links, A -> B and B -> A.
        service = _service(include_unreviewed=True)
        edges = service.repository.edges
        link = next(e for e in edges.values() if e.description == "add PREREQUISITE_FOR sub")
        edges["reversed"] = link.model_copy(update={
            "canonical_id": "reversed", "source_canonical_id": link.target_canonical_id,
            "target_canonical_id": link.source_canonical_id,
        })
        found = service.get_prerequisites(
            link.target_canonical_id, max_depth=3, include_unreviewed=True
        ).prerequisites
        self.assertEqual([item.concept.name for item in found], ["Addition"])


class RelatedTest(unittest.TestCase):
    def test_related_follows_every_knowledge_link_type(self):
        service = _service(include_unreviewed=True)
        vertical = _id(service, "Vertical subtraction")
        related = {
            (r.relationship_type, r.direction, r.concept.name)
            for r in service.get_related_concepts(vertical, include_unreviewed=True).related
        }
        self.assertEqual(related, {
            (RelationshipType.PREREQUISITE_FOR, "incoming", "Subtraction"),
            (RelationshipType.COMPONENT_OF, "incoming", "Regroup in subtraction"),
            (RelationshipType.USES, "outgoing", "Difference"),
        })

    def test_symmetric_links_are_undirected(self):
        service = _service(include_unreviewed=True)
        related = service.get_related_concepts(
            _id(service, "Addition"), include_unreviewed=True
        ).related
        inverse = next(r for r in related if r.relationship_type == RelationshipType.INVERSE_OF)
        self.assertEqual((inverse.direction, inverse.concept.name), ("undirected", "Subtraction"))


class TutorContextTest(unittest.TestCase):
    def test_context_from_free_text(self):
        service = _service(include_unreviewed=True)
        context = build_tutor_graph_context(
            service, "vertical subtraction", max_prerequisite_depth=2, include_unreviewed=True
        )
        self.assertTrue(context.found)
        self.assertEqual(context.concept.name, "Vertical subtraction")
        self.assertEqual({p.concept.name for p in context.prerequisites}, {"Subtraction", "Addition"})
        self.assertEqual(len(context.related), 3)
        self.assertEqual([r.section_id for r in context.rag_section_requests], ["s1"])

    def test_unknown_topic_is_not_found(self):
        self.assertFalse(build_tutor_graph_context(_service(), "photosynthesis").found)


class SectionEntryTest(unittest.TestCase):
    def test_sections_map_to_their_concepts_without_preview(self):
        found = _service().get_concepts_for_sections(["s1", "unknown"])
        self.assertEqual(set(found), {"s1"})
        self.assertEqual({c.name for c in found["s1"]}, {name for name, *_ in ENTITIES.values()})

    def test_context_starts_from_the_rag_sections(self):
        # Word search finds nothing for this question, but RAG found its section.
        question = "what is 52 - 27"
        self.assertFalse(build_tutor_graph_context(_service(), question).found)
        context = build_tutor_graph_context(
            _service(), question, section_ids=["s1", "unknown"], max_entry_concepts=2
        )
        self.assertEqual((context.entry_method, len(context.entry_concepts)), ("sections", 2))
        self.assertEqual(context.concept, context.entry_concepts[0])
        self.assertEqual(context.unmatched_section_ids, ["unknown"])

    def test_question_words_choose_between_concepts_in_a_section(self):
        context = build_tutor_graph_context(
            _service(), "why do I regroup?", section_ids=["s1"], max_entry_concepts=1
        )
        self.assertEqual(context.entry_method, "sections")
        self.assertEqual(context.concept.name, "Regroup in subtraction")

    def test_unknown_sections_fall_back_to_word_search(self):
        context = build_tutor_graph_context(
            _service(), "vertical subtraction", section_ids=["unknown"]
        )
        self.assertEqual(context.entry_method, "text")
        self.assertEqual(context.unmatched_section_ids, ["unknown"])

    def test_several_entries_say_where_each_link_came_from_without_repeats(self):
        service = _service(include_unreviewed=True)
        context = build_tutor_graph_context(
            service, "subtraction", section_ids=["s1"], max_entry_concepts=5,
            include_unreviewed=True,
        )
        entry_ids = {concept.concept_id for concept in context.entry_concepts}
        for item in context.related + context.prerequisites:
            self.assertIn(item.from_concept_id, entry_ids)
        self.assertEqual(len(context.related), len(LINKS))  # every link once, not from both ends


class TieBreakTest(unittest.TestCase):
    def test_shorter_name_wins_a_tie(self):
        names = ["Apply a remainder here", "Find a remainder", "Remainder"]
        ranked = rank("what does the remainder mean", names, 3, key=lambda n: (n, [], None))
        self.assertEqual(ranked[0], "Remainder")


class Neo4jRecordTest(unittest.TestCase):
    """Uses the driver's own Record, Node and Relationship classes. Plain dicts hid a crash:
    Record.data() turns relationships into tuples. The Cypher itself isn't run here."""

    def _repository(self, **values):
        record = Record(values)

        class Driver:
            def execute_query(self, query, **parameters):
                return SimpleNamespace(records=[record])

        return Neo4jGraphQueryRepository(Driver())

    def _node(self, name, node_type="Skill", **extra):
        return Node(Graph(), name, 1, ["Entity", node_type], {
            "canonical_id": name, "node_type": node_type, "name": name, "aliases": [],
            "subject": "mathematics", "grade": 3, **extra,
        })

    def _link(self, kind):
        return Graph().relationship_type(kind)(Graph(), "r", 1, {
            "canonical_id": "r", "review_status": "unreviewed", "description": "why",
        })

    def test_related_and_dependents(self):
        repository = self._repository(
            other=self._node("b"), r=self._link("USES"), direction="outgoing"
        )
        for items in (repository.get_related_concepts("a", frozenset()),
                      repository.get_dependents("a", frozenset())):
            self.assertEqual(items[0].relationship_type, RelationshipType.USES)
            self.assertEqual((items[0].concept.name, items[0].description), ("b", "why"))
            self.assertFalse(items[0].approved)

    def test_exercises(self):
        repository = self._repository(exercise=self._node("e", "Exercise"), r=self._link("ASSESSES"))
        self.assertEqual(repository.get_exercises("a", frozenset())[0].relationship_id, "r")

    def test_only_approved_descriptions_are_shown(self):
        for status, expected in (("approved", "text"), ("unreviewed", None), ("rejected", None),
                                 (None, None)):
            with self.subTest(status=status):
                extra = {"description": "text", "review_status": status}
                node = self._node("a", **extra)
                repository = self._repository(
                    c=node, other=node, pre=node, section_id="s1", r=self._link("USES"),
                    direction="outgoing", depth=1, relationship_ids=["r"],
                    review_statuses=["approved"], descriptions=["why"], provenance_jsons=[],
                    exercise=self._node("e", "Exercise", **extra),
                )
                shown = [
                    repository.search_concepts("a", None, None, 5)[0],
                    repository.get_concept("a"),
                    repository.get_concepts_for_sections(["s1"])["s1"][0],
                    repository.get_prerequisites("x", 1, frozenset())[0].concept,
                    repository.get_dependents("x", frozenset())[0].concept,
                    repository.get_related_concepts("x", frozenset())[0].concept,
                    repository.get_exercises("x", frozenset())[0],
                ]
                self.assertEqual([item.description for item in shown], [expected] * 7)

    def test_sections(self):
        repository = self._repository(section_id="s1", c=self._node("a"))
        found = repository.get_concepts_for_sections(["s1"])
        self.assertEqual([c.name for c in found["s1"]], ["a"])


class CliTest(unittest.TestCase):
    def test_related_command(self):
        service = _service(include_unreviewed=True)
        parser = build_parser()
        args = parser.parse_args(["--include-unreviewed", "related", _id(service, "Difference")])
        names = [r.concept.name for r in run(service, args, parser).related]
        self.assertEqual(names, ["Vertical subtraction"])


if __name__ == "__main__":
    unittest.main()
