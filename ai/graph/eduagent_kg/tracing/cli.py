"""Practise in the terminal and watch mastery change, or print a student's mastery.

    python -m eduagent_kg.tracing.cli --book g4t1 --student s1           # practise
    python -m eduagent_kg.tracing.cli --book g4t1 --student s1 --report  # mastery so far

Run from the repository root. Attempts are kept in data/<book>/attempts.jsonl.
"""

import argparse
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.question_bank.cli import BOOKS

from .attempts import AttemptLog
from .tracer import Course, KnowledgeTracer


def main(argv: list[str] | None = None, *, ask=input) -> int:
    parser = argparse.ArgumentParser(description="Bayesian Knowledge Tracing over the question bank.")
    parser.add_argument("--book", choices=sorted(BOOKS), required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--report", action="store_true", help="Print mastery and stop")
    parser.add_argument("--log", type=Path, help="Attempt log (default: data/<book>/attempts.jsonl)")
    args = parser.parse_args(argv)
    configure_utf8_stdout()

    _, graph, bank_dir = BOOKS[args.book]
    course = Course.load(Path(bank_dir) / "question-bank.jsonl", Path(graph))
    tracer = KnowledgeTracer(course, AttemptLog(args.log or Path(bank_dir).parent / "attempts.jsonl"))
    print(f"{len(course.questions)} questions over {len(course.by_skill)} skills")
    if not args.report:
        practise(tracer, args.student, ask)
    for row in tracer.report(args.student):
        mark = "mastered" if row["mastered"] else ""
        print(f"  {row['mastery']:.2f}  {row['skill']}  {mark}")
    return 0


def practise(tracer: KnowledgeTracer, student: str, ask) -> None:
    print("Type an answer, or 'q' to stop.")
    while (question := tracer.next_question(student)) is not None:
        print(f"\n{question.lesson}\n{question.question}")
        if question.choices:
            print("Options: " + " | ".join(question.choices))
        given = ask("> ").strip()
        if given.lower() in {"q", "quit"}:
            break
        before = {s.canonical_id: tracer.get(student, s.canonical_id) for s in question.skills}
        attempt = tracer.answer(student, question.question_id, given)
        print("Right." if attempt.correct else f"Not quite: the answer is {question.answer}.")
        for skill in question.skills:
            after = tracer.get(student, skill.canonical_id)
            print(f"  {skill.name}: {before[skill.canonical_id]:.2f} -> {after:.2f}")
    else:
        print("No questions left.")


if __name__ == "__main__":
    raise SystemExit(main())
