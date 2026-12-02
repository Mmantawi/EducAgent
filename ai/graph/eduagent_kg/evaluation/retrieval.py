"""Measure how accurately the graph alone, without RAG, answers student questions.

    python -m eduagent_kg.evaluation.retrieval --graph <canonical-graph.json>

It uses the same search and tutor-context code as the API, over the graph JSON in memory, so
it needs no database. It does not test the Neo4j queries. Each question lists:

- ``accepted``: names of the nodes that answer it, best first. Any of them counts, because the
  graph has near-duplicates. Empty means off-topic: search should find nothing.
- ``learn_first``: what a student should know first. Each entry is a group of interchangeable
  node names, found if any of them is among the prerequisites.

Names are checked against the graph, so a rebuild that renames a node fails loudly instead of
quietly lowering the score.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.files import write_json_atomic
from eduagent_kg.ontology import LEARNING_NODES
from eduagent_kg.queries import (
    GraphQueryService, InMemoryGraphRepository, build_tutor_graph_context,
)
from eduagent_kg.schemas.graph import CanonicalGraph

DEFAULT_QUESTIONS = Path(__file__).with_name("retrieval_questions_g3.json")
TOP_K = 5


def evaluate_retrieval(
    graph: CanonicalGraph, questions: list[dict], *, max_depth: int = 2
) -> dict:
    ids_by_name = defaultdict(list)
    for node in graph.nodes:
        if node.node_type in LEARNING_NODES:
            ids_by_name[node.name].append(node.canonical_id)
    _check_names(questions, ids_by_name)

    repository = InMemoryGraphRepository()
    repository.import_graph(graph, include_unreviewed=True)
    service = GraphQueryService(repository)
    results = [_run_question(service, question, ids_by_name, max_depth) for question in questions]

    on_topic = [r for r in results if r["accepted"]]
    off_topic = [r for r in results if not r["accepted"]]
    by_category = defaultdict(list)
    for result in on_topic:
        by_category[result["category"]].append(result)
    return {
        "graph_id": graph.graph_id,
        "max_depth": max_depth,
        "search": {
            "all_on_topic": _search_metrics(on_topic),
            **{category: _search_metrics(rows) for category, rows in by_category.items()},
        },
        "off_topic": {
            "questions": len(off_topic),
            "correctly_empty": sum(not r["found"] for r in off_topic),
        },
        "learn_first": {
            mode: _link_metrics(results, mode) for mode in ("approved_only", "with_unreviewed")
        },
        "questions": results,
    }


def _run_question(service, question, ids_by_name, max_depth) -> dict:
    accepted = question["accepted"]
    found = [c.name for c in service.search_concepts(question["question"], limit=TOP_K).results]
    links = {}
    if question["learn_first"]:
        for mode, unreviewed in (("approved_only", False), ("with_unreviewed", True)):
            # From the best node: are the links good, if search gets it right?
            from_best = {
                item.concept.name for concept_id in ids_by_name[accepted[0]]
                for item in service.get_prerequisites(
                    concept_id, max_depth, include_unreviewed=unreviewed
                ).prerequisites
            }
            # From the question: what would the tutor really get?
            context = build_tutor_graph_context(
                service, question["question"], max_prerequisite_depth=max_depth,
                include_unreviewed=unreviewed,
            )
            links[mode] = {
                "from_best_node": sorted(from_best),
                "from_question": sorted({item.concept.name for item in context.prerequisites}),
            }
    return {
        **question,
        "found": found,
        "rank": next((i for i, name in enumerate(found, 1) if name in accepted), None),
        "prerequisites": links,
    }


def _search_metrics(rows: list[dict]) -> dict:
    total = len(rows)

    def hit_rate(k):
        return _ratio(sum(r["rank"] is not None and r["rank"] <= k for r in rows), total)

    top3 = [name in r["accepted"] for r in rows for name in r["found"][:3]]
    return {
        "questions": total,
        "hit_at_1": hit_rate(1), "hit_at_3": hit_rate(3), "hit_at_5": hit_rate(5),
        "mrr": _ratio(sum(1 / r["rank"] for r in rows if r["rank"]), total),
        # Of the nodes returned in the top 3, the share that are accepted answers. A node that
        # is useful but not listed counts as wrong, so read this as a lower bound.
        "precision_at_3": _ratio(sum(top3), len(top3)),
        "nothing_found": sum(not r["found"] for r in rows),
    }


def _link_metrics(results: list[dict], mode: str) -> dict:
    rows = [r for r in results if r["learn_first"]]
    groups = sum(len(r["learn_first"]) for r in rows)
    metrics = {"questions": len(rows), "groups": groups}
    for start in ("from_best_node", "from_question"):
        names = [r["prerequisites"][mode][start] for r in rows]
        metrics[start] = {
            "recall": _ratio(sum(
                bool(set(group) & set(found))
                for r, found in zip(rows, names) for group in r["learn_first"]
            ), groups),
            "no_prerequisites": sum(not found for found in names),
            "average_returned": _ratio(sum(len(found) for found in names), len(rows)),
        }
    return metrics


def _check_names(questions: list[dict], ids_by_name) -> None:
    used = {
        name for q in questions for names in [q["accepted"], *q["learn_first"]] for name in names
    }
    unknown = sorted(used - set(ids_by_name))
    if unknown:
        raise ValueError("Question set names nodes that are not in this graph: " + ", ".join(unknown))
    for question in questions:
        if question["learn_first"] and not question["accepted"]:
            raise ValueError(f"learn_first needs an accepted node: {question['question']}")


def _ratio(numerator, denominator) -> float:
    return round(numerator / denominator, 3) if denominator else 0.0


def render_report(report: dict, *, show_misses: bool = True) -> str:
    lines = [
        "Search: did the question find an accepted node?",
        f"{'':<14}{'n':>4}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'prec@3':>8}{'empty':>7}",
    ]
    for name, m in report["search"].items():
        lines.append(
            f"{name:<14}{m['questions']:>4}{m['hit_at_1']:>8.2f}{m['hit_at_3']:>8.2f}"
            f"{m['hit_at_5']:>8.2f}{m['mrr']:>8.2f}{m['precision_at_3']:>8.2f}{m['nothing_found']:>7}"
        )
    off = report["off_topic"]
    lines += [
        f"Off-topic questions that correctly found nothing: {off['correctly_empty']}/{off['questions']}",
        "",
        f"Links: were the things to learn first among the prerequisites (depth {report['max_depth']})?",
    ]
    for mode, m in report["learn_first"].items():
        for start in ("from_best_node", "from_question"):
            s = m[start]
            lines.append(
                f"{mode:<16}{start:<15} recall {s['recall']:.2f} of {m['groups']} groups, "
                f"{s['no_prerequisites']}/{m['questions']} questions got no prerequisites, "
                f"{s['average_returned']:.1f} returned on average"
            )
    if show_misses:
        lines += ["", "Search misses (no accepted node in the top 3) and off-topic matches:"]
        for r in report["questions"]:
            missed = r["accepted"] and (r["rank"] is None or r["rank"] > 3)
            if missed or (not r["accepted"] and r["found"]):
                lines.append(f"  [{r['category']}] {r['question']}")
                lines.append(f"      got {r['found'][:3]}, expected {r['accepted'][:2] or 'nothing'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Evaluate graph-only retrieval accuracy.")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--max-depth", type=int, default=2, help="How far to follow prerequisites")
    parser.add_argument("--output", type=Path, help="Also save every question's result as JSON")
    args = parser.parse_args(argv)
    graph = CanonicalGraph.model_validate_json(args.graph.read_text(encoding="utf-8"))
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    report = evaluate_retrieval(graph, questions, max_depth=args.max_depth)
    print(render_report(report))
    if args.output:
        write_json_atomic(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
