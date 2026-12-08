"""Apply human review decisions to a graph and its review queue.

Descriptions are decided by ``review_id``, which is tied to their exact text: approve or reject
it, or use ``edit`` with ``replacement_payload={"description": "..."}`` to correct and approve
it. They come first, so each decision applies to the text the reviewer saw, even if its node
is merged next.

Merges are applied next, in the order given, and everything else after them. A merge changes
the ids of links and of other merge pairs. Decisions may use the id from before or after a
merge, because the pipeline rebuilds the graph and replays every past decision, and some of
those were made on ids that only exist after an earlier merge.

A human decision is never dropped to make a merge work. If two decisions can't both hold,
a ValueError says so, and the graph and queue passed in are left unchanged.
"""

from collections import defaultdict

from eduagent_kg.ontology import MERGEABLE_NODES
from eduagent_kg.resolution.embedding_dedup import merge_groups, redirected_key, survivor_rank
from eduagent_kg.resolution.merger import DESCRIPTION_CATEGORY, sync_description_reviews
from eduagent_kg.schemas.enums import DecisionType, ReviewStatus
from eduagent_kg.schemas.graph import CanonicalGraph, CanonicalRelationship
from eduagent_kg.schemas.review import ReviewDecision, ReviewItem, ReviewQueue

MERGE_CATEGORIES = frozenset({"fuzzy_merge_candidate", "embedding_merge_candidate"})
LINK_CATEGORIES = frozenset({"relationship_approval", "inferred_prerequisite"})
LINK_PREFIX = "review:relationship:"
DECIDED = frozenset({ReviewStatus.APPROVED, ReviewStatus.REJECTED})


def apply_review_decisions(
    graph: CanonicalGraph, queue: ReviewQueue, decisions: list[ReviewDecision]
) -> tuple[CanonicalGraph, ReviewQueue]:
    review = _Review(graph.model_copy(deep=True), queue.model_copy(deep=True))
    waiting, others = [], []
    for decision in decisions:
        item = review.lookup.get(decision.target_id)
        if item is not None and item.category == DESCRIPTION_CATEGORY:
            review.decide_description(item, decision)
        else:
            waiting.append(decision)
    for decision in waiting:
        item = review.lookup.get(decision.target_id)
        if item is not None and item.category in MERGE_CATEGORIES:
            review.decide_merge(item, decision)
        else:
            others.append(decision)
    for decision in others:
        item = review.lookup.get(decision.target_id)
        if item is None:
            raise ValueError(f"Review target not found: {decision.target_id}")
        if item.category in MERGE_CATEGORIES:
            review.decide_merge(item, decision)
        elif item.category == DESCRIPTION_CATEGORY:
            review.decide_description(item, decision)
        else:
            review.decide(item, decision)
    review.drop_pending_structure_merges()
    return review.graph, review.queue


class _Review:
    def __init__(self, graph: CanonicalGraph, queue: ReviewQueue) -> None:
        self.graph = graph
        self.queue = queue
        # Queues saved before descriptions were reviewed don't have items for them.
        self.queue.items = sync_description_reviews(graph, queue.items)
        # Finds an item by any id it has had. Merges add new ids and keep the old ones.
        self.lookup: dict[str, ReviewItem] = {}
        self._add_to_lookup()
        # Items whose link no longer exists after a merge, by id().
        self.closed: set[int] = set()
        # Link decisions made in this call: id(item) -> (decision, link id it was made on).
        self.decided: dict[int, tuple[DecisionType, str]] = {}

    def _add_to_lookup(self) -> None:
        self.lookup.update({item.review_id: item for item in self.queue.items})
        # A link and its warnings share a target id. It means the link, wherever each one is in
        # the queue: approving a warning wouldn't approve anything.
        links_last = sorted(self.queue.items, key=lambda item: item.category in LINK_CATEGORIES)
        self.lookup.update({
            item.target_id: item for item in links_last if item.category != DESCRIPTION_CATEGORY
        })

    # --- descriptions ---

    def decide_description(self, item: ReviewItem, decision: ReviewDecision) -> None:
        node = next((
            node for node in self.graph.nodes if node.canonical_id == item.target_id
            and node.description == item.payload["description"]
        ), None)
        kind = decision.decision
        if kind in (DecisionType.APPROVE, DecisionType.EDIT) and node is None:
            raise ValueError(
                f"Can't approve {decision.target_id}: the graph no longer uses this description."
            )
        if kind == DecisionType.EDIT:
            text = (decision.replacement_payload or {}).get("description")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"To edit {decision.target_id}, put the new text in "
                    'replacement_payload: {"description": "..."}'
                )
            # The id stays the same, so replaying this decision on a rebuilt graph still works.
            node.description = text.strip()
            item.payload = {**item.payload, "description": node.description}
        item.history.append(decision)
        if kind in (DecisionType.APPROVE, DecisionType.EDIT):
            item.status = status = ReviewStatus.APPROVED
        elif kind == DecisionType.REJECT:
            item.status = status = ReviewStatus.REJECTED
        else:
            item.status, status = ReviewStatus.CANDIDATE, ReviewStatus.UNREVIEWED
        if node is not None:
            node.review_status = status

    # --- merges ---

    def decide_merge(self, item: ReviewItem, decision: ReviewDecision) -> None:
        if item.status == ReviewStatus.APPROVED:
            if decision.decision != DecisionType.APPROVE:
                raise ValueError(
                    f"These nodes are already merged, so {decision.target_id} can't be changed to "
                    f"'{decision.decision.value}'. Correct the decisions and apply them to the "
                    "graph from before the merge."
                )
        elif decision.decision == DecisionType.APPROVE:
            if item.status == ReviewStatus.REJECTED:
                raise ValueError(
                    f"Can't merge {decision.target_id}: the pair was rejected, directly or through "
                    "nodes already merged into it. To change that decision, defer it first."
                )
            self._merge(item)
            item.status = ReviewStatus.APPROVED
        elif decision.decision == DecisionType.REJECT:
            item.status = ReviewStatus.REJECTED  # "not the same thing": both nodes stay
        else:
            item.status = ReviewStatus.CANDIDATE
        item.history.append(decision)

    def _merge(self, item: ReviewItem) -> None:
        nodes = {node.canonical_id: node for node in self.graph.nodes}
        pair = [nodes.get(node_id) for node_id in _pair(item)]
        if None in pair:
            raise ValueError("Merge candidate references a missing canonical entity")
        survivor, removed = sorted(pair, key=survivor_rank)
        if (survivor.node_type, survivor.subject, survivor.grade) != (
            removed.node_type, removed.subject, removed.grade
        ):
            raise ValueError("Review cannot merge entities across type, subject, or grade scope")
        if survivor.node_type not in MERGEABLE_NODES:
            raise ValueError(f"Review cannot merge textbook structure ({survivor.node_type.value})")

        if (survivor.description and survivor.description == removed.description
                and {survivor.review_status, removed.review_status} == DECIDED):
            raise ValueError(
                f"'{survivor.name}' and '{removed.name}' have the same description, but it was "
                "approved for one and rejected for the other."
            )

        redirect = {removed.canonical_id: survivor.canonical_id}
        # Link id before the merge -> (type, source, target) after it, or None if it disappears.
        moved = {}
        for edge in self.graph.relationships + self.graph.candidate_relationships:
            moved[edge.canonical_id] = key = redirected_key(edge, redirect)
            if key is None and edge.review_status == ReviewStatus.APPROVED:
                raise ValueError(
                    f"Can't merge '{survivor.name}' and '{removed.name}': the link between them "
                    f"({edge.canonical_id}) is approved, so they were reviewed as different things."
                )
        self._share_decisions(moved)
        self.graph = merge_groups(self.graph, [[survivor.canonical_id, removed.canonical_id]])
        self._update_items(item, redirect, moved)

    def _share_decisions(self, moved: dict[str, tuple | None]) -> None:
        """Give links that are about to become one the decision already made on any of them."""
        same: dict[tuple, list[CanonicalRelationship]] = defaultdict(list)
        for edge in self.graph.relationships + self.graph.candidate_relationships:
            if moved[edge.canonical_id] is not None:
                same[moved[edge.canonical_id]].append(edge)
        for edges in same.values():
            statuses = {edge.review_status for edge in edges} & DECIDED
            if len(edges) == 1 or not statuses:
                continue
            if len(statuses) > 1:
                raise ValueError(
                    "Links that this merge turns into one were both approved and rejected: "
                    + ", ".join(edge.canonical_id for edge in edges)
                )
            status = statuses.pop()
            history = [decision for edge in edges for decision in edge.review_history]
            for edge in edges:
                edge.review_status = status
                edge.review_history = list(history)
                if status == ReviewStatus.REJECTED and edge in self.graph.relationships:
                    self.graph.relationships.remove(edge)
                    self.graph.candidate_relationships.append(edge)

    def _update_items(
        self, merged_item: ReviewItem, redirect: dict[str, str], moved: dict[str, tuple | None]
    ) -> None:
        """Point queue items at the merged node and its links."""
        links = {}  # (type, source, target) -> (link, category of its review item)
        for edges, category in (
            (self.graph.relationships, "relationship_approval"),
            (self.graph.candidate_relationships, "inferred_prerequisite"),
        ):
            links.update({redirected_key(edge, {}): (edge, category) for edge in edges})
        # Links that moved, plus links that others were folded into.
        changed = {
            key for link_id, key in moved.items()
            if key is None or links[key][0].canonical_id != link_id
        }

        kept: dict[str, ReviewItem] = {}
        for item in self.queue.items:
            if item.category in MERGE_CATEGORIES:
                keep = item is merged_item or self._update_merge_item(item, redirect)
            elif item.category == DESCRIPTION_CATEGORY:
                keep = self._update_description(item, redirect)
            elif item.category == "contradictory_relationships":
                keep = self._update_contradiction(item, moved, links)
            elif moved.get(item.target_id, "unknown") in changed:
                keep = self._update_link_item(item, moved[item.target_id], links)
            else:
                keep = True
            if not keep:
                self.closed.add(id(item))
                continue
            other = kept.get(item.review_id)
            if other is None:
                kept[item.review_id] = item
                continue
            # Two items now ask the same question. Keep the answered one.
            winner, loser = (item, other) if other.status not in DECIDED else (other, item)
            winner.history = winner.history + loser.history
            kept[item.review_id] = winner
            for name, found in self.lookup.items():
                if found is loser:
                    self.lookup[name] = winner
        self.queue.items = list(kept.values())
        self._add_to_lookup()

    def _update_merge_item(self, item: ReviewItem, redirect: dict[str, str]) -> bool:
        if item.status == ReviewStatus.APPROVED:
            return True  # already merged; kept as a record
        old = _pair(item)
        new = sorted({redirect.get(node_id, node_id) for node_id in old})
        if len(new) == 1:
            if item.status == ReviewStatus.REJECTED:
                raise ValueError(f"This merge would also merge a rejected pair: {item.review_id}")
            item.status = ReviewStatus.APPROVED
            item.reason += " (Already the same node after other approved merges.)"
        elif new != sorted(old):
            left, right = new
            item.review_id = f"review:merge:{left}:{right}"
            item.target_id = f"{left}|{right}"
            item.payload = {**item.payload, "left_canonical_id": left, "right_canonical_id": right}
        return True

    def _update_description(self, item: ReviewItem, redirect: dict[str, str]) -> bool:
        (survivor_id,) = redirect.values()
        if redirect.get(item.target_id, item.target_id) != survivor_id:
            return True
        node = next(node for node in self.graph.nodes if node.canonical_id == survivor_id)
        if item.payload["description"] != node.description:
            return item.status in DECIDED  # this text wasn't kept; a decision stays on record
        fingerprint = item.review_id.rsplit(":", 1)[1]
        item.review_id = f"review:description:{survivor_id}:{fingerprint}"
        item.target_id = survivor_id
        item.payload = {**item.payload, "name": node.name}
        if node.review_status in DECIDED:
            item.status = node.review_status
        return True

    def _update_contradiction(self, item: ReviewItem, moved: dict, links: dict) -> bool:
        old = item.payload.get("relationship_ids", [])
        if not any(link_id in moved for link_id in old):
            return True
        keys = [moved.get(link_id) for link_id in old]
        if None in keys:
            return False  # one side no longer exists, so nothing contradicts it
        new = sorted(links[key][0].canonical_id for key in keys)
        if new != sorted(old):
            item.review_id = "review:contradiction:" + ":".join(new)
            item.target_id = new[0]
            item.payload = {**item.payload, "relationship_ids": new}
        return True

    def _update_link_item(self, item: ReviewItem, key: tuple | None, links: dict) -> bool:
        if item.category == "missing_evidence":
            if key is None or any(ref.evidence_text for ref in links[key][0].provenance):
                return False
            edge = links[key][0]
            item.review_id = f"review:missing-evidence:{edge.canonical_id}"
        elif item.category in LINK_CATEGORIES:
            if key is None:
                if item.status in DECIDED:
                    self.closed.add(id(item))
                    return True  # a rejected link between the two nodes; kept as a record
                return False
            edge, item.category = links[key]
            item.review_id = f"{LINK_PREFIX}{edge.canonical_id}"
            if edge.review_status in DECIDED:
                item.status = edge.review_status
        else:
            return True
        item.target_id = edge.canonical_id
        item.payload = edge.model_dump(mode="json")
        return True

    def drop_pending_structure_merges(self) -> None:
        """Queues saved before sections were left out still hold them, e.g. two chapter reviews."""
        types = {node.canonical_id: node.node_type for node in self.graph.nodes}
        self.queue.items = [
            item for item in self.queue.items
            if not (
                item.category in MERGE_CATEGORIES and item.status not in DECIDED
                and any(n in types and types[n] not in MERGEABLE_NODES for n in _pair(item))
            )
        ]

    # --- links and everything else ---

    def decide(self, item: ReviewItem, decision: ReviewDecision) -> None:
        if id(item) in self.closed:
            if decision.decision == DecisionType.APPROVE and item.category in LINK_CATEGORIES:
                raise ValueError(
                    f"Can't approve {decision.target_id}: it was a link between two nodes that "
                    "are now merged."
                )
            item.history.append(decision)
            return
        if item.category in LINK_CATEGORIES:
            self._check_combined_link(item, decision)
            status = {
                DecisionType.APPROVE: ReviewStatus.APPROVED, DecisionType.REJECT: ReviewStatus.REJECTED,
            }.get(decision.decision)
            if status is not None and item.status == status:
                # The same answer again, e.g. given on both links before they became one.
                item.history.append(decision)
                for edge in self.graph.relationships + self.graph.candidate_relationships:
                    if edge.canonical_id == item.target_id:
                        edge.review_history = [*edge.review_history, decision]
                return

        item.history.append(decision)
        if decision.decision == DecisionType.APPROVE:
            item.status = ReviewStatus.APPROVED
            if item.category == "inferred_prerequisite":
                _approve_candidate_relationship(self.graph, item.target_id, decision)
            elif item.category == "relationship_approval":
                _approve_existing_relationship(self.graph, item.target_id, decision)
        elif decision.decision == DecisionType.REJECT:
            item.status = ReviewStatus.REJECTED
            if item.category == "relationship_approval":
                _reject_existing_relationship(self.graph, item.target_id, decision)
            else:
                _reject_candidate_relationship(self.graph, item.target_id, decision)
        else:
            item.status = ReviewStatus.CANDIDATE

    def _check_combined_link(self, item: ReviewItem, decision: ReviewDecision) -> None:
        """Refuse opposite decisions on two links that are now one. Changing your mind about a
        single link (same id) is still allowed."""
        if decision.decision not in (DecisionType.APPROVE, DecisionType.REJECT):
            return
        link_id = decision.target_id.removeprefix(LINK_PREFIX)
        previous = self.decided.get(id(item))
        if previous and previous[0] != decision.decision and previous[1] != link_id:
            raise ValueError(
                "Links that a merge turned into one were both approved and rejected: "
                f"{previous[1]}, {link_id}"
            )
        self.decided[id(item)] = (decision.decision, link_id)


def _pair(item: ReviewItem) -> tuple[str, str]:
    return item.payload["left_canonical_id"], item.payload["right_canonical_id"]


def _approve_candidate_relationship(
    graph: CanonicalGraph, relationship_id: str, decision: ReviewDecision
) -> None:
    for index, edge in enumerate(graph.candidate_relationships):
        if edge.canonical_id == relationship_id:
            approved = edge.model_copy(update={
                "review_status": ReviewStatus.APPROVED,
                "review_history": [*edge.review_history, decision],
            })
            graph.relationships.append(approved)
            del graph.candidate_relationships[index]
            return
    raise ValueError(f"Candidate relationship not found: {relationship_id}")


def _reject_candidate_relationship(
    graph: CanonicalGraph, relationship_id: str, decision: ReviewDecision
) -> None:
    for index, edge in enumerate(graph.candidate_relationships):
        if edge.canonical_id == relationship_id:
            graph.candidate_relationships[index] = edge.model_copy(
                update={
                    "review_status": ReviewStatus.REJECTED,
                    "review_history": [*edge.review_history, decision],
                }
            )
            return


def _approve_existing_relationship(
    graph: CanonicalGraph, relationship_id: str, decision: ReviewDecision
) -> None:
    for index, edge in enumerate(graph.relationships):
        if edge.canonical_id == relationship_id:
            graph.relationships[index] = edge.model_copy(update={
                "review_status": ReviewStatus.APPROVED,
                "disposition": edge.disposition,
                "review_history": [*edge.review_history, decision],
            })
            return
    raise ValueError(f"Relationship not found: {relationship_id}")


def _reject_existing_relationship(
    graph: CanonicalGraph, relationship_id: str, decision: ReviewDecision
) -> None:
    for index, edge in enumerate(graph.relationships):
        if edge.canonical_id == relationship_id:
            rejected = edge.model_copy(update={
                "review_status": ReviewStatus.REJECTED,
                "review_history": [*edge.review_history, decision],
            })
            del graph.relationships[index]
            graph.candidate_relationships.append(rejected)
            return
    raise ValueError(f"Relationship not found: {relationship_id}")
