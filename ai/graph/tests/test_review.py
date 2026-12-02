import unittest
from itertools import permutations

from eduagent_kg.ids import make_relationship_id
from eduagent_kg.resolution.embedding_dedup import DedupReport, update_queue
from eduagent_kg.resolution.merger import HierarchicalGraphMerger
from eduagent_kg.schemas.enums import (
    ClaimDisposition, DecisionType, NodeType, RelationshipType, ReviewStatus,
)
from eduagent_kg.schemas.review import ReviewDecision, ReviewItem
from eduagent_kg.validation import GraphValidator, apply_review_decisions

from test_dedup import _fragment
from test_merge import _textbook

C = NodeType.CONCEPT
USES, PRE = RelationshipType.USES, RelationshipType.PREREQUISITE_FOR
APPROVE, REJECT, DEFER = DecisionType.APPROVE, DecisionType.REJECT, DecisionType.DEFER
NAMES = ["Table", "Organized data grid", "Rows and columns layout", "Addition"]
A, B, OTHER, ADD = range(4)


class ReviewMergeCase(unittest.TestCase):
    def build(self, links=(), names=NAMES):
        """links: (type, source index, target index, strength)."""
        self.graph, self.queue, _ = HierarchicalGraphMerger().merge([_fragment(
            "s1", [(name, C) for name in names],
            [(kind, f"n{source}", f"n{target}", strength) for kind, source, target, strength in links],
        )], _textbook())
        by_name = {node.name: node.canonical_id for node in self.graph.nodes}
        self.ids = [by_name[name] for name in names]

    def pair(self, left, right):
        """Queue a merge of two nodes (given by canonical id); returns its review id."""
        left, right = sorted((left, right))
        item = ReviewItem(
            review_id=f"review:merge:{left}:{right}", category="embedding_merge_candidate",
            target_id=f"{left}|{right}", reason="Same idea?",
            payload={"left_canonical_id": left, "right_canonical_id": right, "score": 0.9},
        )
        self.queue.items.append(item)
        return item.review_id

    def link(self, kind, source, target):
        return make_relationship_id(kind.value, self.ids[source], self.ids[target])

    def apply(self, *decisions, graph=None, queue=None):
        result = apply_review_decisions(graph or self.graph, queue or self.queue, [
            ReviewDecision(target_id=target, reviewer_id="teacher", decision=kind, reason="checked")
            for target, kind in decisions
        ])
        self.assertTrue(GraphValidator().validate(result[0]).is_valid)
        return result

    def edges(self, graph, kind):
        return [e for e in graph.relationships + graph.candidate_relationships
                if e.relationship_type == kind]

    def make_inferred(self, link_id):
        """Turn a quoted link into an inferred candidate, as the model's guesses are stored."""
        edge = next(e for e in self.graph.relationships if e.canonical_id == link_id)
        self.graph.relationships.remove(edge)
        self.graph.candidate_relationships.append(edge.model_copy(update={
            "disposition": ClaimDisposition.INFERRED, "review_status": ReviewStatus.CANDIDATE,
            "rationale": "guess",
        }))
        item = next(i for i in self.queue.items if i.review_id == f"review:relationship:{link_id}")
        item.category = "inferred_prerequisite"


class MergeTest(ReviewMergeCase):
    def test_chained_merges_work_in_any_order(self):
        self.build()
        nodes = sorted(self.ids[:3])
        # Every way of linking three nodes with two pairs, including when the shared one is removed.
        for shared in nodes:
            others = [node for node in nodes if node != shared]
            self.build()
            pairs = [self.pair(shared, other) for other in others]
            for order in permutations(pairs):
                with self.subTest(shared=shared, order=order):
                    graph, queue = self.apply(*[(review_id, APPROVE) for review_id in order])
                    self.assertEqual(sum(n.canonical_id in nodes for n in graph.nodes), 1)
                    self.assertFalse([i for i in queue.items if i.category.endswith("merge_candidate")
                                      and i.status == ReviewStatus.CANDIDATE])

    def test_a_pair_already_merged_through_others_is_closed(self):
        self.build()
        ab, b_other = self.pair(*self.ids[:2]), self.pair(*self.ids[1:3])
        a_other = self.pair(self.ids[A], self.ids[OTHER])
        for last in ([], [(a_other, APPROVE)]):
            _, queue = self.apply((ab, APPROVE), (b_other, APPROVE), *last)
            item = next(i for i in queue.items if i.review_id == a_other)
            self.assertEqual(item.status, ReviewStatus.APPROVED)

    def test_keeps_the_plainer_name_and_the_others_as_aliases(self):
        # Same number of sources, so the shorter name wins whichever id sorts first.
        for names in (["Table", "Organized data grid"], ["Grid", "Structured table"],
                      ["Sum", "Addition result"], ["Km", "Kilometer unit"]):
            with self.subTest(names=names):
                self.build(names=names)
                graph, _ = self.apply((self.pair(*self.ids), APPROVE))
                kept = next(n for n in graph.nodes if n.canonical_id in self.ids)
                self.assertEqual((kept.name, kept.aliases), (names[0], [names[1]]))

    def test_combined_links_keep_their_strength_weight_and_descriptions(self):
        self.build([(USES, A, ADD, 3), (USES, B, ADD, 9)])
        graph, _ = self.apply((self.pair(*self.ids[:2]), APPROVE))
        (edge,) = self.edges(graph, USES)
        self.assertEqual((edge.strength, edge.weight), (9, 2))

    def test_textbook_sections_cannot_be_merged(self):
        self.build()
        section = next(n for n in self.graph.nodes if n.node_type == NodeType.SOURCE_SECTION)
        copy = section.model_copy(update={"canonical_id": section.canonical_id + "-2"})
        self.graph.nodes.append(copy)
        review_id = self.pair(section.canonical_id, copy.canonical_id)
        with self.assertRaisesRegex(ValueError, "textbook structure"):
            self.apply((review_id, APPROVE))
        # Queues saved before the fix still hold these pairs; they are dropped, not left pending.
        _, queue = self.apply()
        self.assertNotIn(review_id, [i.review_id for i in queue.items])
        cleaned = update_queue(self.queue, self.graph, DedupReport())
        self.assertNotIn(review_id, [i.review_id for i in cleaned.items])


class LinkReviewTest(ReviewMergeCase):
    """Reviews of links whose nodes get merged."""

    def setUp(self):
        self.build([(USES, A, ADD, 5), (USES, B, ADD, 5)])
        self.old = [self.link(USES, A, ADD), self.link(USES, B, ADD)]
        self.merge = self.pair(*self.ids[:2])

    def test_old_link_ids_still_work_before_or_after_the_merge(self):
        for link_id in self.old + [f"review:relationship:{i}" for i in self.old]:
            for order in permutations([(self.merge, APPROVE), (link_id, APPROVE)]):
                with self.subTest(order=order):
                    graph, _ = self.apply(*order)
                    (edge,) = self.edges(graph, USES)
                    self.assertEqual(edge.review_status, ReviewStatus.APPROVED)
                    self.assertTrue(edge.review_history)

    def test_saved_queue_matches_the_merged_graph(self):
        graph, queue = self.apply((self.merge, APPROVE))
        (edge,) = self.edges(graph, USES)
        items = [i for i in queue.items if i.category == "relationship_approval"]
        self.assertEqual([i.target_id for i in items], [edge.canonical_id])
        self.assertEqual(items[0].payload["weight"], 2)
        # Next review session, using the saved files.
        graph, _ = self.apply((items[0].review_id, APPROVE), graph=graph, queue=queue)
        self.assertEqual(self.edges(graph, USES)[0].review_status, ReviewStatus.APPROVED)

    def test_replaying_every_decision_on_a_rebuilt_graph_works(self):
        # The pipeline rebuilds the graph and replays all decisions, including those made on
        # ids that only exist after an earlier merge.
        second = self.pair(self.ids[B], self.ids[OTHER])
        _, queue = self.apply((self.merge, APPROVE))
        new_link = next(i for i in queue.items if i.category == "relationship_approval").review_id
        new_pair = next(i for i in queue.items if i.category == "embedding_merge_candidate"
                        and i.status == ReviewStatus.CANDIDATE).review_id
        for second_merge in {second, new_pair}:
            graph, _ = self.apply((self.merge, APPROVE), (new_link, APPROVE), (second_merge, APPROVE))
            (edge,) = self.edges(graph, USES)
            self.assertEqual(edge.review_status, ReviewStatus.APPROVED)

    def test_an_earlier_decision_covers_the_unreviewed_twin(self):
        for decision, status in ((APPROVE, ReviewStatus.APPROVED), (REJECT, ReviewStatus.REJECTED)):
            for link_id in self.old:
                with self.subTest(decision=decision, link=link_id):
                    graph, queue = self.apply((link_id, decision))
                    graph, queue = self.apply((self.merge, APPROVE), graph=graph, queue=queue)
                    (edge,) = self.edges(graph, USES)
                    self.assertEqual(edge.review_status, status)
                    self.assertEqual([d.decision for d in edge.review_history], [decision])
                    self.assertEqual(edge in graph.candidate_relationships, decision == REJECT)
                    (item,) = [i for i in queue.items if i.target_id == edge.canonical_id]
                    self.assertEqual(item.status, status)

    def test_the_same_decision_on_both_links_is_fine(self):
        for decision in (APPROVE, REJECT):
            with self.subTest(decision=decision):
                graph, _ = self.apply(
                    (self.merge, APPROVE), *[(link_id, decision) for link_id in self.old]
                )
                self.assertEqual(len(self.edges(graph, USES)[0].review_history), 2)

    def test_opposite_decisions_on_links_that_become_one_are_refused(self):
        approve, reject = (self.old[0], APPROVE), (self.old[1], REJECT)
        with self.assertRaisesRegex(ValueError, "approved and rejected"):
            self.apply((self.merge, APPROVE), approve, reject)
        graph, queue = self.apply(approve, reject)  # fine while they are separate links
        with self.assertRaisesRegex(ValueError, "approved and rejected"):
            self.apply((self.merge, APPROVE), graph=graph, queue=queue)

    def test_an_inferred_link_joins_its_quoted_twin(self):
        for inferred in self.old:
            for decision, status in ((APPROVE, ReviewStatus.APPROVED), (REJECT, ReviewStatus.REJECTED)):
                with self.subTest(inferred=inferred, decision=decision):
                    self.setUp()
                    self.make_inferred(inferred)
                    _, queue = self.apply((self.merge, APPROVE))
                    (item,) = [i for i in queue.items if i.review_id.startswith("review:relationship:")]
                    self.assertEqual(item.category, "relationship_approval")
                    graph, _ = self.apply((self.merge, APPROVE), (inferred, decision))
                    (edge,) = self.edges(graph, USES)
                    self.assertEqual(edge.review_status, status)


class ConflictTest(ReviewMergeCase):
    def test_a_rejected_pair_cannot_be_merged_through_a_third_node(self):
        self.build()
        ab, b_other = self.pair(*self.ids[:2]), self.pair(*self.ids[1:3])
        a_other = self.pair(self.ids[A], self.ids[OTHER])
        decisions = [(ab, APPROVE), (b_other, APPROVE), (a_other, REJECT)]
        for order in permutations(decisions):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "merge"):
                self.apply(*order)

    def test_a_rejection_carries_over_to_the_merged_node(self):
        self.build()
        ab, b_other = self.pair(*self.ids[:2]), self.pair(*self.ids[1:3])
        a_other = self.pair(self.ids[A], self.ids[OTHER])
        _, queue = self.apply((b_other, REJECT), (ab, APPROVE))
        remaining = [i for i in queue.items if i.category == "embedding_merge_candidate"
                     and i.review_id != ab]
        self.assertEqual([i.status for i in remaining], [ReviewStatus.REJECTED])
        with self.assertRaisesRegex(ValueError, "rejected"):
            self.apply((b_other, REJECT), (ab, APPROVE), (a_other, APPROVE))

    def test_a_rejected_merge_can_be_reopened_with_defer(self):
        self.build()
        review_id = self.pair(*self.ids[:2])
        with self.assertRaisesRegex(ValueError, "rejected"):
            self.apply((review_id, REJECT), (review_id, APPROVE))
        graph, _ = self.apply((review_id, REJECT), (review_id, DEFER), (review_id, APPROVE))
        self.assertEqual(sum(n.canonical_id in self.ids[:2] for n in graph.nodes), 1)

    def test_a_merge_cannot_be_undone_by_a_later_decision(self):
        self.build()
        review_id = self.pair(*self.ids[:2])
        with self.assertRaisesRegex(ValueError, "already merged"):
            self.apply((review_id, APPROVE), (review_id, REJECT))

    def test_an_approved_link_between_two_nodes_blocks_merging_them(self):
        self.build([(PRE, A, B, 5)])
        merge, link_id = self.pair(*self.ids[:2]), self.link(PRE, A, B)
        for order in permutations([(merge, APPROVE), (link_id, APPROVE)]):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "between"):
                self.apply(*order)
        graph, queue = self.apply((link_id, APPROVE))
        with self.assertRaisesRegex(ValueError, "between"):
            self.apply((merge, APPROVE), graph=graph, queue=queue)

    def test_an_unreviewed_link_between_merged_nodes_is_removed_and_closed(self):
        self.build([(PRE, A, B, 5)])
        merge, link_id = self.pair(*self.ids[:2]), self.link(PRE, A, B)
        for extra in ([], [(link_id, REJECT)]):
            graph, queue = self.apply((merge, APPROVE), *extra)
            self.assertEqual(self.edges(graph, PRE), [])
            self.assertFalse([i for i in queue.items if i.status == ReviewStatus.CANDIDATE
                              and i.category != "description_approval"])

    def test_inputs_are_not_changed_when_a_decision_is_refused(self):
        self.build()
        review_id = self.pair(*self.ids[:2])
        before = (self.graph.model_dump(), self.queue.model_dump())
        with self.assertRaises(ValueError):
            self.apply((review_id, APPROVE), (review_id, REJECT))
        self.assertEqual((self.graph.model_dump(), self.queue.model_dump()), before)


class OtherReviewItemsTest(ReviewMergeCase):
    def test_contradictions_and_missing_evidence_follow_their_links(self):
        self.build([(PRE, A, ADD, 5), (PRE, ADD, A, 5)])
        # Only A's links exist, so merging into B would change their ids; merge both ways.
        forward, backward = self.link(PRE, A, ADD), self.link(PRE, ADD, A)
        for link_id in (forward, backward):
            self.make_inferred(link_id)
        self.queue.items.append(ReviewItem(
            review_id=f"review:missing-evidence:{forward}", category="missing_evidence",
            target_id=forward, reason="No quote",
        ))
        for edge in self.graph.candidate_relationships:
            edge.provenance = [p.model_copy(update={"evidence_text": None}) for p in edge.provenance]
        # Give B more sources so it is the one that is kept.
        node = next(n for n in self.graph.nodes if n.canonical_id == self.ids[B])
        node.provenance = node.provenance + [
            node.provenance[0].model_copy(update={"source_ref_id": "another"})
        ]
        graph, queue = self.apply((self.pair(*self.ids[:2]), APPROVE))
        link_ids = {e.canonical_id for e in self.edges(graph, PRE)}
        self.assertEqual(link_ids, {self.link(PRE, B, ADD), self.link(PRE, ADD, B)})
        contradiction = next(i for i in queue.items if i.category == "contradictory_relationships")
        self.assertEqual(set(contradiction.payload["relationship_ids"]), link_ids)
        self.assertIn(contradiction.target_id, link_ids)
        missing = next(i for i in queue.items if i.category == "missing_evidence")
        self.assertEqual(missing.target_id, self.link(PRE, B, ADD))


    def test_a_bare_link_id_means_the_link_not_its_warning(self):
        # Both items have the link's id as their target. Approving the warning does nothing.
        for warning_position in (0, None):
            for merge_first in (False, True):
                with self.subTest(warning_position=warning_position, merge_first=merge_first):
                    self.build([(PRE, OTHER, ADD, 5)])
                    link_id = self.link(PRE, OTHER, ADD)
                    edge = next(e for e in self.graph.relationships if e.canonical_id == link_id)
                    edge.provenance = [
                        p.model_copy(update={"evidence_text": None}) for p in edge.provenance
                    ]
                    warning = ReviewItem(
                        review_id=f"review:missing-evidence:{link_id}", category="missing_evidence",
                        target_id=link_id, reason="No quote",
                    )
                    position = len(self.queue.items) if warning_position is None else 0
                    self.queue.items.insert(position, warning)
                    merges = [(self.pair(self.ids[B], self.ids[OTHER]), APPROVE)] if merge_first else []
                    graph, _ = self.apply(*merges, (link_id, APPROVE))
                    self.assertEqual(self.edges(graph, PRE)[0].review_status, ReviewStatus.APPROVED)


class FuzzyCandidateTest(unittest.TestCase):
    def test_similar_section_titles_are_not_suggested_for_merging(self):
        def fragment(section_id):
            made = _fragment(section_id, [("Division", C)])
            return made.model_copy(update={"entities": [
                e.model_copy(update={"name": f"Chapter {section_id[1]} Review and Practice"})
                if e.node_type == NodeType.SOURCE_SECTION else e for e in made.entities
            ]})

        _, queue, _ = HierarchicalGraphMerger().merge([fragment("s1"), fragment("s2")], _textbook())
        self.assertEqual([i for i in queue.items if i.category == "fuzzy_merge_candidate"], [])


class DescriptionTest(ReviewMergeCase):
    def setUp(self):
        self.build()

    def review_id(self, node_id, queue=None):
        (item,) = [i for i in (queue or self.queue).items
                   if i.category == "description_approval" and i.target_id == node_id]
        return item.review_id

    def node(self, graph, node_id):
        return next(n for n in graph.nodes if n.canonical_id == node_id)

    def edit(self, review_id, payload, graph=None, queue=None):
        return apply_review_decisions(graph or self.graph, queue or self.queue, [ReviewDecision(
            target_id=review_id, reviewer_id="teacher", decision=DecisionType.EDIT,
            reason="wrong", replacement_payload=payload)])

    def test_every_description_gets_a_review_item(self):
        with_text = {n.canonical_id for n in self.graph.nodes if n.description}
        items = [i for i in self.queue.items if i.category == "description_approval"]
        self.assertEqual({i.target_id for i in items}, with_text)
        self.assertEqual(with_text, set(self.ids))
        self.assertEqual(items[0].payload["quotes"], ["Multiplication and division"])

    def test_approve_reject_and_defer(self):
        review_id = self.review_id(self.ids[A])
        graph, queue = self.graph, self.queue
        for decision, status in ((APPROVE, ReviewStatus.APPROVED), (REJECT, ReviewStatus.REJECTED),
                                 (DEFER, ReviewStatus.UNREVIEWED)):
            graph, queue = self.apply((review_id, decision), graph=graph, queue=queue)
            self.assertEqual(self.node(graph, self.ids[A]).review_status, status)
            self.assertEqual(self.node(graph, self.ids[B]).review_status, ReviewStatus.UNREVIEWED)
        self.assertEqual(self.review_id(self.ids[A], queue), review_id)

    def test_editing_replaces_the_text_approves_it_and_can_be_replayed(self):
        review_id = self.review_id(self.ids[A])
        for _ in range(2):  # the second time is a replay on the original graph
            graph, queue = self.edit(review_id, {"description": " Rows and columns. "})
            node = self.node(graph, self.ids[A])
            self.assertEqual((node.description, node.review_status),
                             ("Rows and columns.", ReviewStatus.APPROVED))
        graph, queue = self.apply((review_id, DEFER), graph=graph, queue=queue)
        self.assertEqual(self.review_id(self.ids[A], queue), review_id)  # still one item
        graph, _ = self.apply((review_id, REJECT), graph=graph, queue=queue)
        self.assertEqual(self.node(graph, self.ids[A]).review_status, ReviewStatus.REJECTED)

    def test_an_edit_needs_new_text(self):
        for payload in (None, {}, {"description": "  "}, {"description": 5}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "replacement"):
                self.edit(self.review_id(self.ids[A]), payload)

    def test_a_decision_never_applies_to_different_text(self):
        review_id = self.review_id(self.ids[A])
        rebuilt = self.graph.model_copy(deep=True)
        self.node(rebuilt, self.ids[A]).description = "Different text"
        # A new queue doesn't have the old id. An old queue has it, but the text is gone.
        for queue in (self.queue.model_copy(update={"items": []}), self.queue):
            with self.assertRaises(ValueError):
                self.apply((review_id, APPROVE), graph=rebuilt, queue=queue)
        with self.assertRaisesRegex(ValueError, "not found"):  # the node's id isn't enough
            self.apply((self.ids[A], APPROVE))

    def test_an_old_approval_does_not_hide_the_review_of_new_text(self):
        graph, queue = self.apply((self.review_id(self.ids[A]), APPROVE))
        rebuilt = self.graph.model_copy(deep=True)
        self.node(rebuilt, self.ids[A]).description = "Different text"
        _, queue = self.apply(graph=rebuilt, queue=queue)
        pending = [i for i in queue.items if i.category == "description_approval"
                   and i.target_id == self.ids[A] and i.status == ReviewStatus.CANDIDATE]
        self.assertEqual([i.payload["description"] for i in pending], ["Different text"])

    def test_old_queues_get_description_items(self):
        self.queue.items = [i for i in self.queue.items if i.category != "description_approval"]
        _, queue = self.apply()
        self.assertEqual(sum(i.category == "description_approval" for i in queue.items), 4)

    def test_merging_shows_only_text_that_was_approved(self):
        # "Table" is kept (shorter name) and "Organized data grid" is merged into it.
        kept, removed = self.ids[:2]
        texts = {i: self.node(self.graph, i).description for i in (kept, removed)}
        merge = (self.pair(kept, removed), APPROVE)
        kept_id, removed_id = self.review_id(kept), self.review_id(removed)
        cases = [
            ([], texts[kept], ReviewStatus.UNREVIEWED),
            ([(kept_id, APPROVE)], texts[kept], ReviewStatus.APPROVED),
            ([(removed_id, APPROVE)], texts[removed], ReviewStatus.APPROVED),
            ([(removed_id, REJECT)], texts[kept], ReviewStatus.UNREVIEWED),
            ([(kept_id, REJECT)], texts[kept], ReviewStatus.REJECTED),
            ([(kept_id, REJECT), (removed_id, APPROVE)], texts[removed], ReviewStatus.APPROVED),
            ([(kept_id, APPROVE), (removed_id, REJECT)], texts[kept], ReviewStatus.APPROVED),
            ([(kept_id, APPROVE), (removed_id, APPROVE)], texts[kept], ReviewStatus.APPROVED),
        ]
        for decisions, text, status in cases:
            for order in ([merge, *decisions], [*decisions, merge]):
                with self.subTest(order=order):
                    graph, queue = self.apply(*order)
                    node = self.node(graph, kept)
                    self.assertEqual((node.description, node.review_status), (text, status))
                    (item,) = [i for i in queue.items if i.category == "description_approval"
                               and i.target_id == kept and i.payload["description"] == text]
                    expected = ReviewStatus.CANDIDATE if status == ReviewStatus.UNREVIEWED else status
                    self.assertEqual(item.status, expected)

    def test_a_dropped_text_cannot_be_approved_after_the_merge(self):
        kept, removed = self.ids[:2]
        removed_id = self.review_id(removed)
        graph, queue = self.apply((self.pair(kept, removed), APPROVE))
        with self.assertRaises(ValueError):
            self.apply((removed_id, APPROVE), graph=graph, queue=queue)

    def test_same_text_approved_for_one_and_rejected_for_the_other(self):
        kept, removed = self.ids[:2]
        for node_id in (kept, removed):
            self.node(self.graph, node_id).description = "Same text"
        self.queue.items = []
        _, self.queue = self.apply()
        merge = (self.pair(kept, removed), APPROVE)
        first, second = self.review_id(kept), self.review_id(removed)
        with self.assertRaisesRegex(ValueError, "same description"):
            self.apply((first, APPROVE), (second, REJECT), merge)
        graph, queue = self.apply((second, REJECT), merge)
        self.assertEqual(self.node(graph, kept).review_status, ReviewStatus.REJECTED)
        self.assertEqual(self.review_id(kept, queue), first)


if __name__ == "__main__":
    unittest.main()
