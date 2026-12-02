import math
import unittest

from eduagent_kg.resolution.embedding_dedup import (
    MERGE_CATEGORY, DedupReport, block_reason, deduplicate, merge_groups, update_queue,
)
from eduagent_kg.resolution.merger import HierarchicalGraphMerger
from eduagent_kg.schemas.enums import (
    ClaimDisposition, DecisionType, NodeType, RelationshipType, ReviewStatus,
)
from eduagent_kg.schemas.extraction import ExtractedEntity, ExtractedRelationship, GraphFragment
from eduagent_kg.schemas.review import ReviewDecision, ReviewItem
from eduagent_kg.validation import GraphValidator
from eduagent_kg.validation.review import apply_review_decisions

from test_merge import _metadata, _source, _textbook


def _unit(angle_degrees: float) -> list[float]:
    angle = math.radians(angle_degrees)
    return [math.cos(angle), math.sin(angle), 0.0]


# Cosine similarity of two vectors = cos(angle between them).
VECTORS = {
    "Division with a remainder": _unit(0),
    "Division with Remainders": _unit(5),          # cos 5deg = 0.996 -> auto merge
    "Remainder": _unit(60),
    "Convert kilometers to meters": _unit(120),
    "Convert meters to kilometers": _unit(121),    # very close, but a reversed conversion
    "Unit of length": _unit(200),
    "Length unit": _unit(222),                     # cos 22deg = 0.927 -> review, not auto
    "Multiply by 10": _unit(300),
    "Multiply by 100": _unit(301),                 # different numbers
}


class FakeEmbedder:
    def embed(self, texts):
        return [VECTORS[t] for t in texts]


def _fragment(section_id: str, names: list[tuple[str, NodeType]], links=()) -> GraphFragment:
    entities = [
        ExtractedEntity(local_id=f"n{i}", node_type=kind, name=name, description=f"{name} desc",
                        aliases=[], provenance=[_source(section_id)], extraction=_metadata())
        for i, (name, kind) in enumerate(names)
    ]
    entities.append(ExtractedEntity(
        local_id="section", node_type=NodeType.SOURCE_SECTION, name=section_id, aliases=[],
        provenance=[_source(section_id)], extraction=_metadata(), attributes={"section_id": section_id},
    ))
    kinds = {e.local_id: e.node_type for e in entities}
    relationships = [
        ExtractedRelationship(
            local_id=f"r{i}", relationship_type=kind, source_local_id=src, target_local_id=dst,
            source_type=kinds[src], target_type=kinds[dst], provenance=[_source(section_id)],
            extraction=_metadata(), description=f"{section_id} link", strength=strength,
        )
        for i, (kind, src, dst, strength) in enumerate(links)
    ]
    return GraphFragment(fragment_id=f"fragment:{section_id}", document_id="doc", book_id="book",
                         section_id=section_id, entities=entities, relationships=relationships)


C, S = NodeType.CONCEPT, NodeType.SKILL


class EmbeddingDedupTest(unittest.TestCase):
    def setUp(self):
        s1 = _fragment("s1", [("Division with a remainder", C), ("Remainder", C), ("Unit of length", C),
                              ("Multiply by 10", S)],
                       [(RelationshipType.COMPONENT_OF, "n1", "n0", 5)])
        s2 = _fragment("s2", [("Division with Remainders", C), ("Remainder", C), ("Length unit", C),
                              ("Convert kilometers to meters", S), ("Convert meters to kilometers", S),
                              ("Multiply by 100", S)],
                       [(RelationshipType.COMPONENT_OF, "n1", "n0", 8)])
        self.graph, self.queue, _ = HierarchicalGraphMerger().merge([s1, s2], _textbook())
        self.merged, self.new_queue, self.report = deduplicate(self.graph, self.queue, FakeEmbedder())
        self.names = {n.name: n for n in self.merged.nodes}

    def test_near_identical_names_merge_and_links_fold_together(self):
        self.assertEqual(len(self.report.merged), 1)
        survivor = self.names.get("Division with a remainder") or self.names["Division with Remainders"]
        self.assertTrue({"Division with a remainder", "Division with Remainders"}
                        - {survivor.name} <= set(survivor.aliases))
        links = [e for e in self.merged.relationships if e.relationship_type == RelationshipType.COMPONENT_OF]
        self.assertEqual(len(links), 1)                       # the same link from both lessons
        self.assertEqual(links[0].weight, 2)
        self.assertEqual(links[0].strength, 8)
        self.assertEqual(links[0].target_canonical_id, survivor.canonical_id)
        self.assertTrue(GraphValidator().validate(self.merged).is_valid)

    def test_guards_block_reversed_conversions_and_different_numbers(self):
        self.assertIn("Convert kilometers to meters", self.names)
        self.assertIn("Convert meters to kilometers", self.names)
        self.assertIn("Multiply by 10", self.names)
        self.assertIn("Multiply by 100", self.names)
        reasons = {b["reason"] for b in self.report.blocked}
        self.assertIn("different numbers", reasons)
        self.assertTrue(any("different order" in r for r in reasons))

    def test_borderline_pair_goes_to_review_and_approval_merges_it(self):
        items = [i for i in self.new_queue.items if i.category == MERGE_CATEGORY]
        self.assertEqual(len(items), 1)
        self.assertIn("Length unit", items[0].reason)
        decision = ReviewDecision(target_id=items[0].review_id, reviewer_id="teacher",
                                  decision=DecisionType.APPROVE, reason="same idea")
        graph, _ = apply_review_decisions(self.merged, self.new_queue, [decision])
        names = {n.name for n in graph.nodes}
        self.assertEqual(len({"Unit of length", "Length unit"} & names), 1)

    def test_rejecting_a_merge_keeps_both_nodes(self):
        item = next(i for i in self.new_queue.items if i.category == MERGE_CATEGORY)
        decision = ReviewDecision(target_id=item.review_id, reviewer_id="teacher",
                                  decision=DecisionType.REJECT, reason="different")
        graph, queue = apply_review_decisions(self.merged, self.new_queue, [decision])
        self.assertEqual(len(graph.nodes), len(self.merged.nodes))

    def test_link_quoted_in_one_lesson_and_inferred_in_another_is_one_edge(self):
        s1 = _fragment("s1", [("Remainder", C), ("Division with a remainder", C)],
                       [(RelationshipType.COMPONENT_OF, "n0", "n1", 5)])
        s2 = _fragment("s2", [("Remainder", C), ("Division with a remainder", C)],
                       [(RelationshipType.COMPONENT_OF, "n0", "n1", 7)])
        inferred = s2.relationships[0].model_copy(update={
            "rationale": "implied", "extraction": s2.relationships[0].extraction.model_copy(
                update={"disposition": "inferred", "review_status": "candidate"})})
        s2 = s2.model_copy(update={"relationships": [inferred]})
        graph, queue, _ = HierarchicalGraphMerger().merge([s1, s2], _textbook())
        self.assertTrue(GraphValidator().validate(graph).is_valid)
        links = [e for e in graph.relationships if e.relationship_type == RelationshipType.COMPONENT_OF]
        self.assertEqual((len(links), links[0].weight, links[0].strength), (1, 2, 7))
        self.assertFalse(graph.candidate_relationships)
        self.assertFalse([i for i in queue.items if i.category == "inferred_prerequisite"])

    def test_opposite_operations_never_merge(self):
        def node(name):
            return next(n for n in self.graph.nodes if n.name == name).model_copy(update={"name": name})
        base = node("Remainder")
        add = base.model_copy(update={"name": "Add large numbers mentally"})
        sub = base.model_copy(update={"name": "Subtract large numbers mentally"})
        self.assertEqual(block_reason(add, sub), "different operations")
        # Wrong merges seen on the full book before these guards existed.
        wrong = [
            ("Break up the multiplier to multiply", "Break up the multiplicand to multiply"),
            ("Place value shifts left", "Place value shifts right"),
            ("Multiply numbers with zeros", "Multiply by zero"),
            ("Multiply by hundreds", "Multiply by tens and hundreds"),
            ("Subtract large numbers", "Add and subtract large numbers"),
            ("Subtract numbers with borrowing", "Subtract numbers with borrowing mentally"),
            # Grades 4-6.
            ("Commutative property of addition", "Commutative Property of Multiplication"),
            ("Convert Between Metric Mass Units", "Convert between metric units of length"),
            ("Identify Terms in an Expression", "Identify Like Terms in an Expression"),
        ]
        for left, right in wrong:
            with self.subTest(left=left):
                self.assertIsNotNone(block_reason(base.model_copy(update={"name": left}),
                                                  base.model_copy(update={"name": right})))
        right_merges = [
            ("Add numbers mentally", "Add numbers with ones mentally"),
            ("Find a remainder", "Find the remainder in division"),
            ("Length unit", "Unit of Length"),
            ("Convert units", "Convert units of measurement"),
            ("Metric mass units", "Metric units of weight"),
            ("Area model of multiplication", "Area model for multiplication"),
        ]
        for left, right in right_merges:
            with self.subTest(left=left):
                self.assertIsNone(block_reason(base.model_copy(update={"name": left}),
                                               base.model_copy(update={"name": right})))
        self.assertIsNone(block_reason(base.model_copy(update={"name": "Time units"}),
                                       base.model_copy(update={"name": "Time Unit"})))


class QueueAfterDedupTest(unittest.TestCase):
    """A merge changes link ids. Every undecided link must still have a review item, or it
    can never be approved: apply_review_decisions only accepts targets in the queue."""

    PRE, USES = RelationshipType.PREREQUISITE_FOR, RelationshipType.USES

    def build(self, links, inferred=(), quote="quoted"):
        """Merge "Division with Remainders" (n1) into "Division with a remainder" (n0)."""
        names = ["Division with a remainder", "Division with Remainders", "Remainder"]
        fragment = _fragment("s1", [(name, C) for name in names],
                             [(kind, f"n{a}", f"n{b}", 5) for kind, a, b in links])
        relationships = []
        for index, link in enumerate(fragment.relationships):
            update = {"provenance": [p.model_copy(update={"evidence_text": quote})
                                     for p in link.provenance]}
            if index in inferred:
                update |= {"rationale": "implied", "extraction": link.extraction.model_copy(update={
                    "disposition": ClaimDisposition.INFERRED, "review_status": ReviewStatus.CANDIDATE,
                })}
            relationships.append(link.model_copy(update=update))
        self.graph, self.queue, _ = HierarchicalGraphMerger().merge(
            [fragment.model_copy(update={"relationships": relationships})], _textbook())
        by_name = {n.name: n.canonical_id for n in self.graph.nodes}
        self.group = [by_name[name] for name in names[:2]]

    def dedup(self):
        graph = merge_groups(self.graph, [self.group])
        return graph, update_queue(self.queue, graph, DedupReport())

    def link_items(self, queue):
        return [i for i in queue.items if i.review_id.startswith("review:relationship:")]

    def test_a_moved_link_can_still_be_approved(self):
        for inferred, category in (((), "relationship_approval"), ((0,), "inferred_prerequisite")):
            with self.subTest(category=category):
                self.build([(self.USES, 1, 2)], inferred)
                graph, queue = self.dedup()
                (edge,) = [e for e in graph.relationships + graph.candidate_relationships
                           if e.relationship_type == self.USES]
                (item,) = self.link_items(queue)
                self.assertEqual((item.target_id, item.category), (edge.canonical_id, category))
                self.assertEqual(item.status, ReviewStatus.CANDIDATE)
                self.assertEqual(item.payload, edge.model_dump(mode="json"))
                reviewed, _ = apply_review_decisions(graph, queue, [ReviewDecision(
                    target_id=item.review_id, reviewer_id="teacher",
                    decision=DecisionType.APPROVE, reason="ok")])
                self.assertIn(ReviewStatus.APPROVED, [
                    e.review_status for e in reviewed.relationships if e.relationship_type == self.USES])

    def test_combined_links_have_one_up_to_date_item(self):
        self.build([(self.USES, 0, 2), (self.USES, 1, 2)])
        graph, queue = self.dedup()
        (item,) = self.link_items(queue)
        self.assertEqual(item.payload["weight"], 2)

    def test_an_inferred_link_folded_into_a_quoted_one_needs_one_ordinary_review(self):
        for inferred in (0, 1):
            with self.subTest(inferred=inferred):
                self.build([(self.USES, 0, 2), (self.USES, 1, 2)], (inferred,))
                _, queue = self.dedup()
                self.assertEqual([i.category for i in self.link_items(queue)], ["relationship_approval"])

    def test_missing_evidence_warning_follows_its_link(self):
        self.build([(self.PRE, 1, 2)], quote=None)
        graph, queue = self.dedup()
        (edge,) = [e for e in graph.relationships if e.relationship_type == self.PRE]
        warnings = [i.target_id for i in queue.items if i.category == "missing_evidence"]
        self.assertEqual(warnings, [edge.canonical_id])

    def test_contradiction_follows_its_links(self):
        self.build([(self.PRE, 1, 2), (self.PRE, 2, 1)], inferred=(0, 1))
        graph, queue = self.dedup()
        (item,) = [i for i in queue.items if i.category == "contradictory_relationships"]
        self.assertEqual(set(item.payload["relationship_ids"]),
                         {e.canonical_id for e in graph.candidate_relationships})

    def test_a_merge_that_creates_a_contradiction_is_reported(self):
        self.build([(self.PRE, 0, 2), (self.PRE, 2, 1)], inferred=(0, 1))
        self.assertFalse([i for i in self.queue.items if i.category == "contradictory_relationships"])
        _, queue = self.dedup()
        self.assertEqual(sum(i.category == "contradictory_relationships" for i in queue.items), 1)

    def test_decisions_already_made_are_kept_and_not_asked_again(self):
        self.build([(self.PRE, 1, 2), (self.USES, 0, 2)], quote=None)
        target = next(e for e in self.graph.relationships if e.relationship_type == self.PRE)
        for decision, status in ((DecisionType.APPROVE, ReviewStatus.APPROVED),
                                 (DecisionType.REJECT, ReviewStatus.REJECTED)):
            with self.subTest(decision=decision):
                self.build([(self.PRE, 1, 2), (self.USES, 0, 2)], quote=None)
                self.graph, self.queue = apply_review_decisions(self.graph, self.queue, [
                    ReviewDecision(target_id=f"review:relationship:{target.canonical_id}",
                                   reviewer_id="teacher", decision=decision, reason="checked")])
                graph, queue = self.dedup()
                (edge,) = [e for e in graph.relationships + graph.candidate_relationships
                           if e.relationship_type == self.PRE]
                self.assertEqual(edge.review_status, status)
                self.assertFalse([i for i in queue.items if i.target_id == edge.canonical_id
                                  and i.status == ReviewStatus.CANDIDATE])

    def test_running_it_again_changes_nothing(self):
        self.build([(self.USES, 1, 2), (self.PRE, 0, 2)], inferred=(1,), quote=None)
        graph, queue = self.dedup()
        self.assertEqual(update_queue(queue, graph, DedupReport()), queue)


class MergedAwayPairTest(unittest.TestCase):
    """The duplicate step used to lose review pairs whose node was merged into another."""

    NAMES = ["Estimate a sum", "Estimating sums", "Rounding", "Sum estimate table"]

    def setUp(self):
        self.graph, self.queue, _ = HierarchicalGraphMerger().merge(
            [_fragment("s1", [(name, S) for name in self.NAMES])], _textbook())
        self.queue = self.queue.model_copy(update={
            "items": [i for i in self.queue.items if not i.category.endswith("merge_candidate")]})
        by_name = {n.name: n.canonical_id for n in self.graph.nodes}
        self.kept, self.removed, self.other, self.third = (by_name[n] for n in self.NAMES)

    def candidate(self, left, right, score=0.9):
        names = {n.canonical_id: n.name for n in self.graph.nodes}
        return {"left": names[left], "right": names[right], "score": score,
                "left_id": left, "right_id": right}

    def update(self, candidates=(), groups=None):
        groups = groups or [[self.kept, self.removed]]
        graph = merge_groups(self.graph, groups)
        queue = update_queue(self.queue, graph, DedupReport(candidates=list(candidates)), groups)
        return graph, queue, [i for i in queue.items if i.category.endswith("merge_candidate")]

    def test_it_moves_to_the_kept_node_and_can_be_approved(self):
        graph, queue, (item,) = self.update([self.candidate(self.removed, self.other)])
        self.assertEqual(set(item.target_id.split("|")), {self.kept, self.other})
        self.assertIn("After a merge", item.reason)
        reviewed, _ = apply_review_decisions(graph, queue, [ReviewDecision(
            target_id=item.review_id, reviewer_id="teacher",
            decision=DecisionType.APPROVE, reason="same")])
        self.assertEqual(len(reviewed.nodes), len(graph.nodes) - 1)

    def test_the_same_pair_is_asked_once_with_the_direct_comparison(self):
        _, _, (item,) = self.update([self.candidate(self.removed, self.other, 0.92),
                                     self.candidate(self.kept, self.other, 0.87)])
        self.assertIn("0.87", item.reason)
        self.assertNotIn("After a merge", item.reason)

    def test_both_sides_can_move_and_a_pair_inside_one_group_is_dropped(self):
        _, _, (item,) = self.update(
            [self.candidate(self.removed, self.third), self.candidate(self.kept, self.removed)],
            [[self.kept, self.removed], [self.other, self.third]])
        self.assertEqual(set(item.target_id.split("|")), {self.kept, self.other})

    def test_pairs_already_in_the_queue_move_too(self):
        for other in (self.removed, self.kept):
            left, right = sorted((other, self.other))
            self.queue.items.append(ReviewItem(
                review_id=f"review:merge:{left}:{right}", category="fuzzy_merge_candidate",
                target_id=f"{left}|{right}", reason="Names are similar.",
                payload={"left_canonical_id": left, "right_canonical_id": right, "score": 0.9}))
        _, _, (item,) = self.update()
        self.assertEqual({item.payload["left_canonical_id"], item.payload["right_canonical_id"]},
                         {self.kept, self.other})


if __name__ == "__main__":
    unittest.main()
