import unittest

from eduagent_kg.resolution.loops import break_loops
from eduagent_kg.resolution.merger import HierarchicalGraphMerger
from eduagent_kg.schemas.enums import DecisionType, NodeType, RelationshipType, ReviewStatus
from eduagent_kg.schemas.review import ReviewDecision
from eduagent_kg.validation import GraphValidator, apply_review_decisions

from test_dedup import _fragment
from test_merge import _textbook

NAMES = ["Decimal grid", "Place value", "Comparing decimals", "Rounding"]
GRID, PLACE, COMPARE, ROUND = range(4)


def _graph(*links, kind=RelationshipType.PREREQUISITE_FOR, approved=()):
    """links: (source index, target index, strength). approved: (source, target) pairs."""
    graph, queue, _ = HierarchicalGraphMerger().merge([_fragment(
        "s1", [(name, NodeType.CONCEPT) for name in NAMES],
        [(kind, f"n{source}", f"n{target}", strength) for source, target, strength in links],
    )], _textbook())
    for edge in graph.relationships:
        if _links(graph, [edge]) & set(approved):
            edge.review_status = ReviewStatus.APPROVED
    return graph, queue


def _links(graph, edges):
    """(source, target) of the links between the test's concepts."""
    index = {n.canonical_id: NAMES.index(n.name) for n in graph.nodes if n.name in NAMES}
    return {(index[e.source_canonical_id], index[e.target_canonical_id]) for e in edges
            if e.source_canonical_id in index and e.target_canonical_id in index}


class BreakLoopsTest(unittest.TestCase):
    def assertValid(self, graph):
        self.assertTrue(GraphValidator().validate(graph).is_valid)

    def test_the_weakest_link_goes_to_review_and_nothing_is_lost(self):
        graph, queue = _graph((GRID, PLACE, 8), (PLACE, COMPARE, 3), (COMPARE, GRID, 6),
                              (COMPARE, ROUND, 1))
        self.assertFalse(GraphValidator().validate(graph).is_valid)
        before = graph.model_dump(), queue.model_dump()
        fixed, reviews, moved = break_loops(graph, queue)

        self.assertValid(fixed)
        self.assertEqual(len(moved), 1)
        self.assertEqual(_links(fixed, fixed.candidate_relationships), {(PLACE, COMPARE)})
        # The last link is weaker, but it isn't part of the loop.
        self.assertEqual(_links(fixed, fixed.relationships),
                         {(GRID, PLACE), (COMPARE, GRID), (COMPARE, ROUND)})
        # Still one review item per link, and the moved one says why.
        self.assertEqual([i.review_id for i in reviews.items], [i.review_id for i in queue.items])
        link = fixed.candidate_relationships[0]
        self.assertEqual(link.review_status, ReviewStatus.CANDIDATE)
        item = next(i for i in reviews.items
                    if i.review_id == f"review:relationship:{link.canonical_id}")
        self.assertEqual(item.category, "inferred_prerequisite")
        self.assertIn("Place value -> Comparing decimals -> Decimal grid -> Place value", item.reason)
        self.assertEqual((graph.model_dump(), queue.model_dump()), before)

    def test_several_loops_through_one_node(self):
        fixed, _, moved = break_loops(*_graph(
            (GRID, PLACE, 5), (PLACE, GRID, 7), (PLACE, ROUND, 8), (ROUND, COMPARE, 8),
            (COMPARE, PLACE, 3), (PLACE, COMPARE, 9),
        ))
        self.assertValid(fixed)
        self.assertEqual(_links(fixed, fixed.candidate_relationships),
                         {(GRID, PLACE), (COMPARE, PLACE)})
        self.assertEqual(len(moved), 2)

    def test_approved_links_never_move(self):
        links = (GRID, PLACE, 1), (PLACE, GRID, 9)
        fixed, _, _ = break_loops(*_graph(*links, approved=[(GRID, PLACE)]))
        self.assertEqual(_links(fixed, fixed.relationships), {(GRID, PLACE)})
        self.assertEqual(_links(fixed, fixed.candidate_relationships), {(PLACE, GRID)})
        # People approved the whole loop, so it's still reported.
        fixed, _, moved = break_loops(*_graph(*links, approved=[(GRID, PLACE), (PLACE, GRID)]))
        self.assertEqual(moved, [])
        self.assertFalse(GraphValidator().validate(fixed).is_valid)

    def test_only_links_that_must_not_loop_are_changed(self):
        for kind, count in ((RelationshipType.USES, 0), (RelationshipType.IS_A, 1),
                            (RelationshipType.COMPONENT_OF, 1)):
            with self.subTest(kind=kind):
                moved = break_loops(*_graph((GRID, PLACE, 5), (PLACE, GRID, 4), kind=kind))[2]
                self.assertEqual(len(moved), count)

    def test_a_reviewer_can_choose_the_other_link(self):
        fixed, queue, _ = break_loops(*_graph((GRID, PLACE, 8), (PLACE, GRID, 3)))
        kept = next(e for e in fixed.relationships
                    if e.relationship_type == RelationshipType.PREREQUISITE_FOR)
        moved = fixed.candidate_relationships[0]
        final, _ = apply_review_decisions(fixed, queue, [
            ReviewDecision(target_id=link.canonical_id, reviewer_id="teacher",
                           decision=decision, reason="checked")
            for link, decision in ((kept, DecisionType.REJECT), (moved, DecisionType.APPROVE))
        ])
        self.assertEqual(_links(final, final.relationships), {(PLACE, GRID)})
        self.assertValid(final)


if __name__ == "__main__":
    unittest.main()
