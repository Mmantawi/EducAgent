"""Build the question bank for one or more books, from the repo root:

    # every book in BOOKS (Grade 3-6 Math, term 1)
    python -m eduagent_kg.question_bank.cli --all --base-url http://localhost:8000/v1 --model qwen3-14b

    # one book, any paths
    python -m eduagent_kg.question_bank.cli --sections data/g5t1/sections.jsonl \
        --graph data/g5t1/kaggle_prereq_fixed/canonical-graph.prereq.json --output data/g5t1/question_bank

Run with ai/graph on PYTHONPATH. Endpoint defaults come from EDUAGENT_KG_LLM_* (see config.py).
Writes question-bank.jsonl, review.csv and report.json per book. Re-running is cheap: lessons
whose prompt hasn't changed reuse the saved model answer.
"""

import argparse
import logging
from pathlib import Path

from eduagent_kg.config import Settings
from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.extraction.cli import sections_to_textbook

from .assemble import load_lesson_skills
from .model import OpenAICompatibleQuestionModel
from .runner import QuestionBankRunner

# name: (sections, graph, output). The graphs are the ones the evaluation report uses.
BOOKS = {
    "g3t1": ("data/g3t1/sections_v2.jsonl", "data/g3t1/kaggle_step4/canonical-graph.final.json", "data/g3t1/question_bank"),
    "g4t1": ("data/g4t1/sections.jsonl", "data/g4t1/kaggle_prereq_fixed/canonical-graph.prereq.json", "data/g4t1/question_bank"),
    "g5t1": ("data/g5t1/sections.jsonl", "data/g5t1/kaggle_prereq_fixed/canonical-graph.prereq.json", "data/g5t1/question_bank"),
    "g6t1": ("data/g6t1/sections.jsonl", "data/g6t1/kaggle_prereq_fixed/canonical-graph.prereq.json", "data/g6t1/question_bank"),
}


def main(argv: list[str] | None = None, *, model=None) -> int:
    configure_utf8_stdout()
    settings = Settings()
    parser = argparse.ArgumentParser(description="Build a knowledge-tracing question bank from textbook lessons.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help=f"Every preset book: {', '.join(BOOKS)}")
    which.add_argument("--books", nargs="+", choices=sorted(BOOKS), help="Some preset books")
    which.add_argument("--sections", type=Path, help="Sections JSONL of one book")
    parser.add_argument("--graph", type=Path, help="Canonical graph of that book (with --sections)")
    parser.add_argument("--output", type=Path, help="Output folder (with --sections)")
    parser.add_argument("--base-url", default=settings.llm_base_url)
    parser.add_argument("--model", default=settings.llm_model)
    parser.add_argument("--max-tokens", type=int, default=max(settings.llm_max_tokens, 8000))
    parser.add_argument("--concurrency", type=int, default=settings.extraction_max_concurrency)
    parser.add_argument("--max-sections", type=int, help="Only the first N lessons (for a quick test)")
    parser.add_argument("--section-ids", nargs="+", help="Only these lessons")
    parser.add_argument("--no-structured-output", action="store_true", help="For servers without JSON-schema support")
    parser.add_argument("--force", action="store_true", help="Ask the model again even when an answer is saved")
    args = parser.parse_args(argv)
    if args.sections and not (args.graph and args.output):
        parser.error("--sections needs --graph and --output")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.sections:
        books = {"book": (args.sections, args.graph, args.output)}
    else:
        books = {name: BOOKS[name] for name in (args.books or BOOKS)}
    model = model or OpenAICompatibleQuestionModel(
        base_url=args.base_url, model=args.model, api_key=settings.llm_api_key,
        max_tokens=args.max_tokens, structured_output=not args.no_structured_output,
    )

    failures = 0
    for name, (sections_path, graph_path, output) in books.items():
        sections_path, graph_path, output = Path(sections_path), Path(graph_path), Path(output)
        missing = [str(p) for p in (sections_path, graph_path) if not p.is_file()]
        if missing:
            print(f"[{name}] SKIPPED, file not found: {', '.join(missing)}")
            failures += 1
            continue
        sections = sections_to_textbook(sections_path).sections
        if args.section_ids:
            sections = [s for s in sections if s.section_id in set(args.section_ids)]
        if args.max_sections is not None:
            sections = sections[:args.max_sections]
        skills, descriptions = load_lesson_skills(graph_path)
        output.mkdir(parents=True, exist_ok=True)
        report = QuestionBankRunner(
            model, output, concurrency=args.concurrency, max_retries=settings.extraction_max_retries,
        ).run(sections, skills, descriptions, force=args.force)
        print(f"[{name}] {report['questions']} questions from {report['lessons']} lessons, "
              f"{report['kt_ready']} ready for knowledge tracing, skill coverage {report['skill_coverage']}, "
              f"{report['by_answer_check'].get('mismatch', 0)} answer mismatches -> {output}")
        for section in report["sections"]:
            if section["error"]:
                print(f"  FAILED {section['lesson']}: {section['error']}")
        failures += report["lessons_failed"] > 0
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
