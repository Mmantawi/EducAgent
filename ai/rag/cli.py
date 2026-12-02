"""Build the curriculum index, search it, or measure it. Run from the repository root.

    python -m ai.rag.cli build data/g3t1/kaggle_step4/textbook.json   # one or more books
    python -m ai.rag.cli search "how do I check a division answer?" --grade 3
    python -m ai.rag.cli evaluate

``build`` replaces the whole index, so pass every book each time. Use the same textbook.json
the graph was built from: its section_ids are what link the two.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from ai.rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE
from ai.rag.evaluate import DEFAULT_QUESTIONS, evaluate, load_questions
from ai.rag.index import DEFAULT_DB, build_index
from ai.rag.search import METHODS, CurriculumRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Curriculum RAG index.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Chroma folder")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="Replace the index with these textbooks")
    build.add_argument("textbooks", type=Path, nargs="+", help="textbook.json files")
    build.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Max words per chunk")
    build.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    search = commands.add_parser("search", help="Show the best chunks for a question")
    search.add_argument("query")
    search.add_argument("--grade", type=int)
    search.add_argument("-k", type=int, default=4)
    search.add_argument("--method", choices=METHODS, default="hybrid")

    measure = commands.add_parser("evaluate", help="Hit rate and MRR for each search method")
    measure.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    measure.add_argument("-k", type=int, default=4)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # textbook text isn't printable in cp1252
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "build":
        count = build_index(args.textbooks, args.db, size=args.size, overlap=args.overlap)
        print(f"Indexed {count} chunks in {args.db}")
        return 0

    try:
        retriever = CurriculumRetriever.open(args.db)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if args.command == "search":
        for hit in retriever.search(args.query, args.k, args.grade, args.method):
            chunk = hit.chunk
            print(f"{hit.score:.3f}  {' > '.join(chunk.heading_path)}  "
                  f"({chunk.source} p.{chunk.page_start}-{chunk.page_end})")
            print(f"       {chunk.section_id}")
            print(f"       {chunk.text[:200]}\n")
        return 0

    questions = load_questions(args.questions)
    for method in METHODS:
        result = evaluate(retriever, questions, args.k, method)
        print(f"{method:<7} hit@{args.k} {result.hit_rate:.2f}  MRR {result.mrr:.2f}  "
              f"({result.total} questions, {result.skipped} skipped: book not indexed)")
        for question, found in result.misses:
            print(f"   MISS {question}\n        got {found}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
