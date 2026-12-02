"""Measure the knowledge graph, the RAG index, and both together. Writes one JSON file.

    py -3.11 -m ai.eval_report.metrics --output data/eval/metrics.json

Needs the RAG index (python -m ai.rag.cli build ...) and the graph JSON files below. It makes
no model calls: everything is retrieval and structure. RAG context metrics use RAGAS's
ID-based definitions with textbook section ids as the context ids:
    precision = retrieved ids that are correct / retrieved ids
    recall    = correct ids that were retrieved / correct ids
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ai" / "graph"))

from ai.rag.evaluate import is_correct, load_questions  # noqa: E402
from ai.rag.search import METHODS, CurriculumRetriever  # noqa: E402
from eduagent_kg.evaluation.retrieval import DEFAULT_QUESTIONS, evaluate_retrieval  # noqa: E402
from eduagent_kg.ontology import KNOWLEDGE_RELATIONSHIPS, LEARNING_NODES  # noqa: E402
from eduagent_kg.queries import (  # noqa: E402
    GraphQueryService, InMemoryGraphRepository, build_tutor_graph_context,
)
from eduagent_kg.resolution.merger import sync_description_reviews  # noqa: E402
from eduagent_kg.schemas.graph import CanonicalGraph  # noqa: E402
from eduagent_kg.schemas.review import ReviewQueue  # noqa: E402
from eduagent_kg.validation import GraphValidator  # noqa: E402

BOOKS = {
    3: ("data/g3t1/kaggle_step4", "final"),
    4: ("data/g4t1/kaggle_prereq_fixed", "prereq"),
    5: ("data/g5t1/kaggle_prereq_fixed", "prereq"),
    6: ("data/g6t1/kaggle_prereq_fixed", "prereq"),
}
K = 4
WEAK = ("helps", "reinforces", "provides a foundation", "similar", "related", "familiarity")


def document_id(grade: int) -> str:
    return f"egypt-moe-math-g{grade}-t1-2026-2027-en"


def wilson(hits: int, total: int) -> list[float]:
    """95% interval for a proportion; honest for small question sets."""
    if not total:
        return [0.0, 0.0]
    p, z = hits / total, 1.96
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 3) if values else 0.0


def rate(flags: list[bool]) -> dict:
    return {"value": mean(flags), "ci95": wilson(sum(flags), len(flags)), "n": len(flags)}


def load(grade: int):
    folder, suffix = BOOKS[grade]
    folder = REPO / folder
    graph = CanonicalGraph.model_validate_json(
        (folder / f"canonical-graph.{suffix}.json").read_text(encoding="utf-8"))
    queue = ReviewQueue.model_validate_json(
        (folder / f"review-queue.{suffix}.json").read_text(encoding="utf-8"))
    textbook = json.loads((folder / "textbook.json").read_text(encoding="utf-8"))
    return graph, queue, textbook


def service_for(graph: CanonicalGraph, preview: bool) -> GraphQueryService:
    repository = InMemoryGraphRepository()
    repository.import_graph(graph, include_unreviewed=preview)
    return GraphQueryService(repository)


# ---------------------------------------------------------------------------------- graph

def graph_structure(grade: int, graph: CanonicalGraph, queue: ReviewQueue, textbook: dict) -> dict:
    nodes = {n.canonical_id: n for n in graph.nodes}
    knowledge = [n for n in graph.nodes if n.node_type in LEARNING_NODES]
    all_links = graph.relationships + graph.candidate_relationships
    between = [e for e in all_links if e.relationship_type in KNOWLEDGE_RELATIONSHIPS]
    prereqs = [e for e in between if e.relationship_type.value == "PREREQUISITE_FOR"]
    order = {s["section_id"]: i for i, s in enumerate(textbook["sections"])}

    def first(node_id):
        return min((order.get(p.section_id, 10**6) for p in nodes[node_id].provenance), default=10**6)

    linked = {i for e in between for i in (e.source_canonical_id, e.target_canonical_id)}
    supported = defaultdict(set)
    for e in graph.relationships:
        if e.relationship_type.value == "SUPPORTED_BY" and e.source_canonical_id in nodes \
                and nodes[e.source_canonical_id].node_type in LEARNING_NODES:
            supported[nodes[e.target_canonical_id].attributes.get("section_id")].add(e.source_canonical_id)
    with_text = [s for s in textbook["sections"]
                 if any(line.strip() not in {h.strip() for h in s["heading_path"]}
                        for line in s["text"].splitlines() if line.strip())]
    items = [i for i in sync_description_reviews(graph, queue.items) if i.status.value == "candidate"]
    pending = Counter(i.category for i in items)
    report = GraphValidator().validate(graph)
    return {
        "grade": grade,
        "valid": report.is_valid,
        "issues": len(report.issues),
        "lessons": len(textbook["sections"]),
        "lessons_with_text": len(with_text),
        "lessons_with_concepts": sum(bool(supported.get(s["section_id"])) for s in with_text),
        "concepts": sum(n.node_type.value == "Concept" for n in knowledge),
        "skills": sum(n.node_type.value == "Skill" for n in knowledge),
        "concepts_skills_per_lesson": round(mean(len(supported.get(s["section_id"], ())) for s in with_text), 2),
        "links_between_concepts_skills": len(between),
        "links_by_type": dict(Counter(e.relationship_type.value for e in between).most_common()),
        "links_per_concept_skill": round(len(between) / max(1, len(knowledge)), 2),
        "isolated_concepts_skills": sum(n.canonical_id not in linked for n in knowledge),
        "quoted_links": rate([any(p.evidence_text for p in e.provenance) for e in between]),
        "prerequisites": len(prereqs),
        "prerequisites_across_lessons": sum(first(e.source_canonical_id) != first(e.target_canonical_id) for e in prereqs),
        "prerequisites_against_lesson_order": sum(first(e.source_canonical_id) > first(e.target_canonical_id) for e in prereqs),
        "prerequisites_weak_reason": sum(any(w in (e.description or e.rationale or "").lower() for w in WEAK) for e in prereqs),
        "cycles": sum(len(v) for v in report.cycles_by_type.values()),
        "approved_concept_skill_links": sum(e.review_status.value == "approved" for e in between),
        "approved_descriptions": sum(n.review_status.value == "approved" for n in knowledge),
        "pending_review": {
            "duplicate_pairs": pending["embedding_merge_candidate"] + pending["fuzzy_merge_candidate"],
            "descriptions": pending["description_approval"],
            "links": pending["relationship_approval"] + pending["inferred_prerequisite"],
        },
    }


def extraction_summary(grade: int) -> dict:
    folder = REPO / BOOKS[grade][0]
    path = folder / "extraction-report.json"
    if grade != 3 and not path.is_file():
        path = REPO / f"data/g{grade}t1/kaggle_full/extraction-report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    results = report["results"]
    fragments = list(path.parent.glob(f"{document_id(grade)}/fragments/*.json"))
    warnings = [w for f in fragments for w in json.loads(f.read_text(encoding="utf-8"))["warnings"]]
    return {"lessons": len(results), "succeeded": sum(r["status"] == "succeeded" for r in results),
            "model": report.get("model"), "warnings": len(warnings),
            "lessons_with_warnings": sum(bool(json.loads(f.read_text(encoding="utf-8"))["warnings"]) for f in fragments)}


# ---------------------------------------------------------------------------------- RAG

def gold_sections(retriever, question) -> set[str]:
    return {c.section_id for c in retriever.chunks if is_correct(c, question)}


def rag_scores(chunks, gold: set[str], question, k: int) -> dict:
    top = chunks[:k]
    relevant = [is_correct(c, question) for c in top]
    ids = list(dict.fromkeys(c.section_id for c in top))
    first = next((i for i, ok in enumerate(relevant, 1) if ok), None)
    dcg = sum(1 / math.log2(i + 1) for i, ok in enumerate(relevant, 1) if ok)
    available = sum(1 for c in chunks if is_correct(c, question))  # in the ranked list we have
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, max(available, 1)) + 1))
    return {
        "hit": first is not None, "rr": 1 / first if first else 0.0,
        "precision": sum(relevant) / len(top) if top else 0.0,  # RAGAS ID-based, per chunk
        "recall": len(gold & set(ids)) / len(gold) if gold else 0.0,  # RAGAS ID-based
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def unique_sections(chunks, limit: int) -> list[str]:
    return list(dict.fromkeys(c.section_id for c in chunks))[:limit]


def section_scores(sections: list[str], gold: set[str]) -> dict:
    hits = [s in gold for s in sections]
    first = next((i for i, ok in enumerate(hits, 1) if ok), None)
    return {"hit": first is not None, "rr": 1 / first if first else 0.0,
            "precision": sum(hits) / len(sections) if sections else 0.0,
            "recall": len(gold & set(sections)) / len(gold) if gold else 0.0, "returned": len(sections)}


def summarise(rows: list[dict]) -> dict:
    return {
        "hit": rate([r["hit"] for r in rows]), "mrr": mean(r["rr"] for r in rows),
        "precision": mean(r["precision"] for r in rows), "recall": mean(r["recall"] for r in rows),
        **({"ndcg": mean(r["ndcg"] for r in rows)} if rows and "ndcg" in rows[0] else {}),
        **({"returned": mean(r["returned"] for r in rows)} if rows and "returned" in rows[0] else {}),
    }


def evaluate_rag(retriever, questions) -> dict:
    grade_of = {document_id(g): g for g in BOOKS}
    out = {"k": K, "questions": len(questions), "by_grade": dict(Counter(grade_of[q["source"]] for q in questions)),
           "methods": {}, "hit_at_k_curve": {}, "latency_ms": {}}
    for method in METHODS:
        for use_grade in (False, True):
            rows, by_grade, times = [], defaultdict(list), []
            for q in questions:
                grade = grade_of[q["source"]]
                start = time.perf_counter()
                hits = retriever.search(q["question"], 10, grade if use_grade else None, method)
                times.append((time.perf_counter() - start) * 1000)
                row = rag_scores([h.chunk for h in hits], gold_sections(retriever, q), q, K)
                rows.append(row)
                by_grade[grade].append(row)
            key = f"{method}|{'grade' if use_grade else 'no_filter'}"
            out["methods"][key] = {"all": summarise(rows),
                                   **{f"g{g}": summarise(r) for g, r in sorted(by_grade.items())}}
            out["latency_ms"][key] = {"median": round(statistics.median(times), 1),
                                      "p95": round(sorted(times)[int(0.95 * (len(times) - 1))], 1)}
    for method in METHODS:
        curve = []
        for k in range(1, 11):
            curve.append(mean(rag_scores([h.chunk for h in retriever.search(q["question"], 10, grade_of[q["source"]], method)],
                                         gold_sections(retriever, q), q, k)["hit"] for q in questions))
        out["hit_at_k_curve"][method] = curve
    chunks = retriever.chunks
    out["index"] = {"chunks": len(chunks), "sections": len({c.section_id for c in chunks}),
                    "books": len({c.source for c in chunks}),
                    "median_words_per_chunk": statistics.median(len(c.text.split()) for c in chunks)}
    return out


# ---------------------------------------------------------------------------------- together

def graph_sections(context) -> list[str]:
    """Sections the graph context points to: entry concepts' sources first."""
    ordered = [s.section_id for c in context.entry_concepts for s in c.sources]
    ordered += [r.section_id for r in context.rag_section_requests]
    return list(dict.fromkeys(ordered))


def evaluate_together(retriever, questions, graphs) -> dict:
    grade_of = {document_id(g): g for g in BOOKS}
    services = {g: {p: service_for(graph, p) for p in (False, True)} for g, graph in graphs.items()}
    rows = defaultdict(list)
    for q in questions:
        grade = grade_of[q["source"]]
        gold = gold_sections(retriever, q)
        hits = retriever.search(q["question"], 12, grade, "hybrid")
        rag = unique_sections([h.chunk for h in hits], K)
        rows["rag"].append(section_scores(rag, gold))
        service = services[grade][True]
        alone = build_tutor_graph_context(service, q["question"], max_entry_concepts=3)
        rows["graph"].append(section_scores(graph_sections(alone)[:K], gold) if alone.found
                             else section_scores([], gold))
        for preview in (False, True):
            ctx = build_tutor_graph_context(services[grade][preview], q["question"], section_ids=rag,
                                            include_unreviewed=preview, max_prerequisite_depth=1)
            combined = list(dict.fromkeys(rag + (graph_sections(ctx) if ctx.found else [])))
            key = "together_preview" if preview else "together_approved_only"
            rows[key].append({**section_scores(combined, gold),
                              "prerequisites": len(ctx.prerequisites) if ctx.found else 0,
                              "extra_sections": len(combined) - len(rag)})
    out = {name: {**summarise(r),
                  **({"prerequisites_per_question": mean(x["prerequisites"] for x in r),
                      "extra_sections_per_question": mean(x["extra_sections"] for x in r)} if "prerequisites" in r[0] else {})}
           for name, r in rows.items()}
    return out


def graph_question_set(retriever, graph3: CanonicalGraph) -> dict:
    """Grade 3 graph questions: does starting from RAG's sections find the right concept, and
    are the things to learn first among the prerequisites and their lessons?"""
    questions = json.loads(Path(DEFAULT_QUESTIONS).read_text(encoding="utf-8"))
    names = {n.canonical_id: n.name for n in graph3.nodes}
    lesson_of = {n.name: {p.section_id for p in n.provenance} for n in graph3.nodes if n.node_type in LEARNING_NODES}
    service = service_for(graph3, True)
    rows = defaultdict(list)
    for q in [q for q in questions if q["accepted"]]:
        hits = retriever.search(q["question"], 12, 3, "hybrid")
        rag = unique_sections([h.chunk for h in hits], K)
        for how, ctx in (("words_only", build_tutor_graph_context(service, q["question"], include_unreviewed=True)),
                         ("from_rag_sections", build_tutor_graph_context(service, q["question"], section_ids=rag,
                                                                          include_unreviewed=True))):
            entries = [c.name for c in ctx.entry_concepts] if ctx.found else []
            rank = next((i for i, n in enumerate(entries, 1) if n in q["accepted"]), None)
            prereq_names = {p.concept.name for p in ctx.prerequisites} if ctx.found else set()
            row = {"hit1": rank == 1, "hit3": rank is not None, "rr": 1 / rank if rank else 0.0}
            if q["learn_first"]:
                row["learn_first_concepts"] = mean(bool(set(g) & prereq_names) for g in q["learn_first"])
                wanted = [set().union(*(lesson_of.get(n, set()) for n in g)) for g in q["learn_first"]]
                rag_only, combined = set(rag), set(rag) | set(graph_sections(ctx) if ctx.found else [])
                row["learn_first_lessons_rag"] = mean(bool(w & rag_only) for w in wanted)
                row["learn_first_lessons_combined"] = mean(bool(w & combined) for w in wanted)
            rows[how].append(row)
    out = {}
    for how, r in rows.items():
        with_lf = [x for x in r if "learn_first_concepts" in x]
        out[how] = {"questions": len(r), "entry_hit_at_1": rate([x["hit1"] for x in r]),
                    "entry_hit_at_3": rate([x["hit3"] for x in r]), "entry_mrr": mean(x["rr"] for x in r),
                    "learn_first_questions": len(with_lf),
                    "learn_first_concepts_found": mean(x["learn_first_concepts"] for x in with_lf),
                    "learn_first_lessons_rag_only": mean(x["learn_first_lessons_rag"] for x in with_lf),
                    "learn_first_lessons_with_graph": mean(x["learn_first_lessons_combined"] for x in with_lf)}
    return out


def linking(retriever, graphs) -> dict:
    out = {}
    for grade, graph in graphs.items():
        rag = {c.section_id for c in retriever.chunks if c.source == document_id(grade)}
        sections = {n.attributes.get("section_id") for n in graph.nodes if n.node_type.value == "SourceSection"}
        supported = {n.attributes.get("section_id") for n in graph.nodes if n.canonical_id in {
            e.target_canonical_id for e in graph.relationships if e.relationship_type.value == "SUPPORTED_BY"}}
        out[f"g{grade}"] = {"rag_sections": len(rag), "in_graph": len(rag & sections),
                            "with_concepts": len(rag & supported)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the graph, RAG, and both together.")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "eval" / "metrics.json")
    args = parser.parse_args(argv)
    start = time.time()
    retriever = CurriculumRetriever.open()
    questions = load_questions()
    loaded = {g: load(g) for g in BOOKS}
    graphs = {g: v[0] for g, v in loaded.items()}
    g3_retrieval = evaluate_retrieval(graphs[3], json.loads(Path(DEFAULT_QUESTIONS).read_text(encoding="utf-8")))
    result = {
        "graph": {
            "structure": {f"g{g}": graph_structure(g, *loaded[g]) for g in BOOKS},
            "extraction": {f"g{g}": extraction_summary(g) for g in BOOKS},
            "search_g3": {k: g3_retrieval[k] for k in ("search", "off_topic", "learn_first")},
        },
        "rag": evaluate_rag(retriever, questions),
        "together": {
            "sections_54": evaluate_together(retriever, questions, graphs),
            "concepts_g3": graph_question_set(retriever, graphs[3]),
            "linking": linking(retriever, graphs),
        },
        "seconds": round(time.time() - start, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} in {result['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
