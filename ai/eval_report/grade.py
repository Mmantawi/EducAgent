"""Model-graded checks of the graph and of what RAG and the graph retrieve.

    py -3.11 -m ai.eval_report.grade build --output data/eval/grading/jobs.jsonl   # here
    python grade.py run jobs.jsonl answers.jsonl --base-url http://localhost:8000/v1  # on Kaggle
    py -3.11 -m ai.eval_report.grade score --jobs ... --answers ... --output data/eval/graded.json

Four kinds of job, each one short question with a reason and a verdict:
- link: is this link between two concepts/skills correct for a student in this grade?
- description: is this description of a concept/skill mathematically correct?
- rag_chunk / graph_concept: does this retrieved context help answer the student's question?
  (RAGAS-style context relevance, graded by a model, with no tutor answer needed.)

``run`` needs only the standard library and ``openai``, so it can be copied alone to a GPU box.
Answers are appended as they come, so a stopped run continues where it left off.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERDICTS = {
    "link": ["correct", "wrong", "unsure"],
    "description": ["correct", "wrong", "unsure"],
    "rag_chunk": ["relevant", "partly", "not_relevant"],
    "graph_concept": ["relevant", "partly", "not_relevant"],
}
PROMPT_VERSION = "grade-v1"
# Descriptions a person already found to be wrong (grade 5 decimal rules), to test the grader.
KNOWN_WRONG_DESCRIPTIONS = {
    (5, "Divide by power of ten"), (5, "Multiply by power of ten"), (5, "Decimal point movement"),
    (5, "Use standard algorithm to multiply decimals"),
}


def schema(kind: str) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
            "properties": {"reason": {"type": "string", "maxLength": 400},
                           "verdict": {"type": "string", "enum": VERDICTS[kind]}}}


# ------------------------------------------------------------------------------------ run

def run(jobs_path: Path, answers_path: Path, base_url: str, model: str, concurrency: int) -> int:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="not-needed", timeout=300, max_retries=3)
    jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = set()
    if answers_path.is_file():
        done = {json.loads(line)["id"] for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [job for job in jobs if job["id"] not in done]
    print(f"{len(jobs)} jobs, {len(done)} already answered, {len(todo)} to do", flush=True)
    lock, failed, counter = threading.Lock(), [], [0]

    def ask(job):
        try:
            reply = client.chat.completions.create(
                model=model, temperature=0, max_tokens=400,
                messages=[{"role": "system", "content": "You are a careful primary-school maths teacher. Reply with JSON only."},
                          {"role": "user", "content": job["prompt"]}],
                response_format={"type": "json_schema", "json_schema": {"name": "Grade", "schema": schema(job["kind"])}},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            parsed = json.loads(reply.choices[0].message.content)
            assert parsed["verdict"] in VERDICTS[job["kind"]]
            row = {"id": job["id"], "verdict": parsed["verdict"], "reason": parsed["reason"]}
        except Exception as error:  # keep going; the job is retried on the next run
            with lock:
                failed.append(f"{job['id']}: {type(error).__name__}: {str(error)[:200]}")
            return
        with lock:
            with answers_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            counter[0] += 1
            if counter[0] % 200 == 0:
                print(f"  {counter[0]}/{len(todo)} answered", flush=True)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(ask, todo))
    print(f"answered {counter[0]}, failed {len(failed)}", flush=True)
    for line in failed[:20]:
        print("  FAILED", line)
    return 1 if failed else 0


# ------------------------------------------------------------------------------------ build

def build(output: Path) -> dict:
    """Write every job. Needs the graphs and the RAG index (run with py -3.11)."""
    from ai.eval_report.metrics import BOOKS, K, document_id, gold_sections, load, service_for, unique_sections
    from ai.rag.evaluate import load_questions
    from ai.rag.search import CurriculumRetriever
    from eduagent_kg.ontology import KNOWLEDGE_RELATIONSHIPS, LEARNING_NODES, RELATIONSHIP_MEANINGS
    from eduagent_kg.queries import build_tutor_graph_context

    jobs = []

    def add(kind, grade, prompt, **meta):
        jobs.append({"id": f"{kind}:{len(jobs)}", "kind": kind, "grade": grade, "prompt": prompt, "meta": meta})

    graphs = {}
    for grade in BOOKS:
        graph, _, textbook = load(grade)
        graphs[grade] = graph
        nodes = {n.canonical_id: n for n in graph.nodes}
        heading = {s["section_id"]: s["heading"] for s in textbook["sections"]}

        def where(node):
            return "; ".join(dict.fromkeys(heading.get(p.section_id, "?") for p in node.provenance)) or "?"

        def quotes(refs, limit=3):
            found = list(dict.fromkeys(p.evidence_text.strip() for p in refs if p.evidence_text))[:limit]
            return "\n".join(f'- "{q[:300]}"' for q in found) or "- (none)"

        for edge in graph.relationships + graph.candidate_relationships:
            if edge.relationship_type not in KNOWLEDGE_RELATIONSHIPS:
                continue
            a, b = nodes[edge.source_canonical_id], nodes[edge.target_canonical_id]
            kind = edge.relationship_type.value
            add("link", grade, f"""Check one link in a knowledge graph of the grade {grade} Egyptian primary maths textbook.

A: [{a.node_type.value}] {a.name}  (taught in: {where(a)})
B: [{b.node_type.value}] {b.name}  (taught in: {where(b)})
Link: A {kind} B
What {kind} means: {RELATIONSHIP_MEANINGS[edge.relationship_type]}
Reason given when the link was made: {edge.description or edge.rationale or "(none)"}
Textbook quotes supporting it:
{quotes(edge.provenance)}

Is this link correct and useful for a grade {grade} student?
- "correct": true as stated, with the right direction and type.
- "wrong": false, backwards, the wrong type, or (for PREREQUISITE_FOR) only loosely related rather than needed first.
- "unsure": you cannot tell from this information.
Give a one or two sentence reason first.""",
                link_type=kind, suggested=edge.disposition.value == "inferred", link_id=edge.canonical_id,
                source=a.name, target=b.name)

        for node in graph.nodes:
            if node.node_type not in LEARNING_NODES or not node.description:
                continue
            add("description", grade, f"""Check the description of one item in a knowledge graph of the grade {grade} Egyptian primary maths textbook.

Item: [{node.node_type.value}] {node.name}  (taught in: {where(node)})
Description: {node.description}
Textbook quotes where it appears:
{quotes(node.provenance)}

Is the description mathematically correct, and does it describe this item correctly for a grade {grade} student?
- "correct": accurate, with no false rule or misleading generalisation.
- "wrong": contains a mathematical error, a false general rule, or describes something else.
- "unsure": you cannot tell.
Give a one or two sentence reason first.""", node_id=node.canonical_id, name=node.name, node_type=node.node_type.value)

    retriever = CurriculumRetriever.open()
    grade_of = {document_id(g): g for g in BOOKS}
    services = {g: service_for(graph, True) for g, graph in graphs.items()}
    context_prompt = """A grade {grade} student asked a maths tutor:
"{question}"

One piece of context was retrieved for the tutor:
{context}

Does this context help the tutor answer the question?
- "relevant": directly about what the student asked.
- "partly": related topic, but only somewhat useful.
- "not_relevant": does not help with this question.
Give a one sentence reason first."""
    for number, q in enumerate(load_questions()):
        grade = grade_of[q["source"]]
        gold = gold_sections(retriever, q)
        hits = retriever.search(q["question"], K, grade, "hybrid")
        for rank, hit in enumerate(hits, 1):
            chunk = hit.chunk
            add("rag_chunk", grade, context_prompt.format(grade=grade, question=q["question"], context=(
                f"Textbook lesson: {' > '.join(chunk.heading_path)}\nText:\n{chunk.text}")),
                question=number, rank=rank, section_id=chunk.section_id, gold=chunk.section_id in gold)
        rag = unique_sections([h.chunk for h in retriever.search(q["question"], 12, grade, "hybrid")], K)
        for how, ctx in (("words", build_tutor_graph_context(services[grade], q["question"], include_unreviewed=True)),
                         ("rag_sections", build_tutor_graph_context(services[grade], q["question"], section_ids=rag,
                                                                    include_unreviewed=True))):
            for rank, concept in enumerate(ctx.entry_concepts if ctx.found else [], 1):
                lessons = "; ".join(dict.fromkeys(s.section_id for s in concept.sources))
                node = graphs[grade]  # names of the lessons, for the grader
                names = {n.attributes.get("section_id"): n.name for n in node.nodes if n.node_type.value == "SourceSection"}
                add("graph_concept", grade, context_prompt.format(grade=grade, question=q["question"], context=(
                    f"Knowledge-graph item: [{concept.node_type.value}] {concept.name}\n"
                    f"Taught in: {'; '.join(names.get(s.section_id, '?') for s in concept.sources)}")),
                    question=number, rank=rank, entry=how, concept=concept.name,
                    gold=bool({s.section_id for s in concept.sources} & gold))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for job in jobs:
            stream.write(json.dumps(job, ensure_ascii=False) + "\n")
    counts = {}
    for job in jobs:
        counts[job["kind"]] = counts.get(job["kind"], 0) + 1
    return counts


# ------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Model-graded checks of the graph and retrieval.")
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("--output", type=Path, required=True)
    r = commands.add_parser("run")
    r.add_argument("jobs", type=Path)
    r.add_argument("answers", type=Path)
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--model", default="qwen3-14b")
    r.add_argument("--concurrency", type=int, default=16)
    s = commands.add_parser("score")
    s.add_argument("--jobs", type=Path, required=True)
    s.add_argument("--answers", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True, help="graded.json")
    s.add_argument("--sheets", type=Path, required=True, help="Folder for likely-wrong and teacher-check CSVs")
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(args.output)))
        return 0
    if args.command == "score":
        result = score(args.jobs, args.answers, args.sheets)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["coverage"]))
        return 0
    return run(args.jobs, args.answers, args.base_url, args.model, args.concurrency)


# ------------------------------------------------------------------------------------ score

def _wilson(hits: int, total: int) -> list[float]:
    if not total:
        return [0.0, 0.0]
    p, z = hits / total, 1.96
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * (p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5 / (1 + z * z / total)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _share(rows: list[dict], verdict: str) -> dict:
    hits = sum(r["verdict"] == verdict for r in rows)
    return {"value": round(hits / len(rows), 3) if rows else 0.0, "ci95": _wilson(hits, len(rows)), "n": len(rows)}


def _context_precision(labels: list[int]) -> float:
    """RAGAS context precision@K: mean of precision@k over the ranks k that are relevant."""
    if not any(labels):
        return 0.0
    return sum(sum(labels[:k]) / k for k in range(1, len(labels) + 1) if labels[k - 1]) / sum(labels)


def score(jobs_path: Path, answers_path: Path, sheets: Path) -> dict:
    import csv
    import random
    from collections import defaultdict

    jobs = {j["id"]: j for j in (json.loads(l) for l in jobs_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    answers = {}
    for line in answers_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            answers[row["id"]] = row  # a retry overwrites a failed earlier one
    rows = [{**jobs[i], **answers[i]} for i in jobs if i in answers]
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    out = {"coverage": {"jobs": len(jobs), "answered": len(rows),
                        "by_kind": {k: len(v) for k, v in sorted(by.items())}}}

    # Graph accuracy: links and descriptions, by grade.
    graph = {}
    for grade in sorted({r["grade"] for r in by["link"] + by["description"]}):
        links = [r for r in by["link"] if r["grade"] == grade]
        prereq = [r for r in links if r["meta"]["link_type"] == "PREREQUISITE_FOR"]
        descriptions = [r for r in by["description"] if r["grade"] == grade]
        graph[f"g{grade}"] = {
            "links": {v: _share(links, v) for v in VERDICTS["link"]},
            "prerequisites": {v: _share(prereq, v) for v in VERDICTS["link"]},
            "other_links": {v: _share([r for r in links if r not in prereq], v) for v in VERDICTS["link"]},
            "suggested_links_correct": _share([r for r in links if r["meta"]["suggested"]], "correct"),
            "quoted_links_correct": _share([r for r in links if not r["meta"]["suggested"]], "correct"),
            "descriptions": {v: _share(descriptions, v) for v in VERDICTS["description"]},
            "by_link_type": {t: _share([r for r in links if r["meta"]["link_type"] == t], "correct")
                             for t in sorted({r["meta"]["link_type"] for r in links})},
        }
    out["graph_accuracy"] = graph

    # Context relevance (RAGAS-style, graded by the model, no answer needed).
    def relevance(rows_for, label_of):
        per_q = defaultdict(list)
        for r in sorted(rows_for, key=lambda r: (r["meta"]["question"], r["meta"]["rank"])):
            per_q[r["meta"]["question"]].append(label_of(r["verdict"]))
        strict = [[1 if x == 1.0 else 0 for x in labels] for labels in per_q.values()]
        return {
            "questions": len(per_q),
            "any_relevant": round(sum(any(s) for s in strict) / max(1, len(per_q)), 3),
            "any_relevant_ci95": _wilson(sum(any(s) for s in strict), len(per_q)),
            "share_relevant": round(sum(map(sum, strict)) / max(1, sum(map(len, strict))), 3),
            "share_relevant_or_partly": round(sum(sum(x > 0 for x in l) for l in per_q.values())
                                              / max(1, sum(map(len, per_q.values()))), 3),
            "context_precision": round(sum(_context_precision(s) for s in strict) / max(1, len(per_q)), 3),
            "items": sum(map(len, per_q.values())),
        }

    score_of = {"relevant": 1.0, "partly": 0.5, "not_relevant": 0.0}.get
    rag = by["rag_chunk"]
    out["context_relevance"] = {
        "rag": relevance(rag, score_of),
        "graph_words": relevance([r for r in by["graph_concept"] if r["meta"]["entry"] == "words"], score_of),
        "graph_rag_sections": relevance([r for r in by["graph_concept"] if r["meta"]["entry"] == "rag_sections"], score_of),
    }
    together = defaultdict(list)
    for r in rag + [r for r in by["graph_concept"] if r["meta"]["entry"] == "rag_sections"]:
        together[r["meta"]["question"]].append(r["verdict"] == "relevant")
    out["context_relevance"]["together_any_relevant"] = round(
        sum(any(v) for v in together.values()) / max(1, len(together)), 3)
    # Is the grader sensible? Chunks from the labelled lesson should mostly be called relevant.
    out["grader_check"] = {
        "rag_gold_called_relevant": _share([r for r in rag if r["meta"]["gold"]], "relevant"),
        "rag_other_called_relevant": _share([r for r in rag if not r["meta"]["gold"]], "relevant"),
    }

    # Does the grader catch errors we already know about?
    repo = Path(__file__).resolve().parents[2]
    link_verdict = {r["meta"]["link_id"]: r["verdict"] for r in by["link"]}
    flagged = defaultdict(list)
    for sheet in sorted(repo.glob("data/g*t1/review/3-links.csv")):
        with sheet.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                link = row["review_id"].removeprefix("review:relationship:")
                for flag in filter(None, row["flags"].split("; ")):
                    if flag in ("taught after the item that needs it", "reason sounds related, not needed first") \
                            and link in link_verdict:
                        flagged[flag].append(link_verdict[link])
    known = [r for r in by["description"] if (r["grade"], r["meta"]["name"]) in KNOWN_WRONG_DESCRIPTIONS]
    out["grader_check"].update({
        "flagged_links_called_wrong": {flag: {"wrong": v.count("wrong"), "n": len(v)} for flag, v in flagged.items()},
        "known_wrong_descriptions_caught": {"caught": sum(r["verdict"] == "wrong" for r in known), "n": len(known),
                                            "missed": [r["meta"]["name"] for r in known if r["verdict"] != "wrong"]},
    })

    # Sheets: what reviewers should look at first, and a blind sample for a teacher.
    sheets.mkdir(parents=True, exist_ok=True)
    wrong = [r for r in by["link"] + by["description"] if r["verdict"] == "wrong"]
    with (sheets / "likely-wrong.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["grade", "kind", "item", "link", "to", "grader_reason"])
        for r in sorted(wrong, key=lambda r: (r["grade"], r["kind"], r["meta"].get("source") or r["meta"].get("name"))):
            m = r["meta"]
            writer.writerow([r["grade"], r["kind"], m.get("source") or m.get("name"), m.get("link_type", ""),
                             m.get("target", ""), r["reason"]])
    rng = random.Random(7)
    sample = []
    for kind in ("link", "description"):
        for verdict in ("correct", "wrong", "unsure"):
            pool = [r for r in by[kind] if r["verdict"] == verdict]
            sample += rng.sample(pool, min(len(pool), {"correct": 12, "wrong": 10, "unsure": 3}[verdict]))
    rng.shuffle(sample)
    with (sheets / "teacher-check.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["check_id", "grade", "what_to_check", "teacher_verdict (correct / wrong / unsure)", "note"])
        for n, r in enumerate(sample, 1):
            question = r["prompt"].split("\n\nIs ")[0]  # the item, without the grading instructions
            writer.writerow([n, r["grade"], question, "", ""])
    (sheets / "teacher-check-key.json").write_text(json.dumps(
        [{"check_id": n, "job_id": r["id"], "model_verdict": r["verdict"]} for n, r in enumerate(sample, 1)],
        indent=1), encoding="utf-8")
    out["sheets"] = {"likely_wrong": len(wrong), "teacher_check": len(sample)}
    return out


if __name__ == "__main__":
    sys.exit(main())
