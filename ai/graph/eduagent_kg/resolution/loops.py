"""Break loops among links that must not have any, such as prerequisites (A before B before A).

Each lesson is extracted separately, so together the lessons can contradict each other, and one
loop makes the whole graph invalid. Of the links in a loop, the weakest one moves to the
candidates and its review item says why. A person decides whether it was wrong. Nothing is
deleted, and approved links are never moved: if only those are left in a loop, the validator
still reports it.
"""

import networkx as nx

from eduagent_kg.ontology import ACYCLIC_RELATIONSHIPS
from eduagent_kg.schemas.enums import ReviewStatus
from eduagent_kg.schemas.graph import CanonicalGraph, CanonicalRelationship
from eduagent_kg.schemas.review import ReviewQueue

from .merger import link_review_item


def break_loops(
    graph: CanonicalGraph, queue: ReviewQueue
) -> tuple[CanonicalGraph, ReviewQueue, list[str]]:
    """Return the graph and queue without loops, and a line about each link that moved."""
    graph, queue = graph.model_copy(deep=True), queue.model_copy(deep=True)
    names = {node.canonical_id: node.name for node in graph.nodes}
    moved: list[str] = []
    for kind in sorted(ACYCLIC_RELATIONSHIPS):
        edges = [edge for edge in graph.relationships if edge.relationship_type == kind]
        while (found := _weakest_in_a_loop(edges)) is not None:
            weakest, loop = found
            edges.remove(weakest)
            graph.relationships.remove(weakest)
            candidate = weakest.model_copy(update={"review_status": ReviewStatus.CANDIDATE})
            graph.candidate_relationships.append(candidate)
            path = " -> ".join(names[node_id] for node_id in loop)
            _update_review(queue, candidate, path)
            moved.append(
                f"{names[weakest.source_canonical_id]} -> {names[weakest.target_canonical_id]} "
                f"({kind.value}, strength {weakest.strength}); loop: {path}"
            )
    if moved:
        graph.candidate_relationships.sort(key=lambda edge: edge.canonical_id)
    return graph, queue, moved


def _weakest_in_a_loop(
    edges: list[CanonicalRelationship],
) -> tuple[CanonicalRelationship, list[str]] | None:
    """The weakest unapproved link that is part of a loop, and one loop it is in."""
    links = nx.DiGraph((edge.source_canonical_id, edge.target_canonical_id) for edge in edges)
    group = {
        node: number
        for number, nodes in enumerate(nx.strongly_connected_components(links)) for node in nodes
    }
    # Both ends in the same group means there is also a way back, which makes a loop.
    in_loops = [
        edge for edge in edges
        if group[edge.source_canonical_id] == group[edge.target_canonical_id]
        and edge.review_status != ReviewStatus.APPROVED
    ]
    if not in_loops:
        return None
    weakest = min(in_loops, key=lambda e: (e.strength or 0, e.weight, e.canonical_id))
    back = nx.shortest_path(links, weakest.target_canonical_id, weakest.source_canonical_id)
    return weakest, [weakest.source_canonical_id, *back]


def _update_review(queue: ReviewQueue, edge: CanonicalRelationship, path: str) -> None:
    fresh = link_review_item(edge, candidate=True)
    fresh.reason = (
        f"This {edge.relationship_type.value} link was the weakest in a loop: {path}. "
        "Approve it only if another link in the loop is rejected."
    )
    for index, item in enumerate(queue.items):
        if item.review_id == fresh.review_id:
            queue.items[index] = fresh.model_copy(update={"history": item.history})
            return
    queue.items.append(fresh)
