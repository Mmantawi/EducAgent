"""Teachers' decisions on questions: kept apart from the bank so rebuilding the bank never loses them.

A teacher fills in ``review.csv`` or ``generated-review.csv`` (one row per question):

- ``review_status``: ``approve``, ``fix`` or ``reject`` (empty = not reviewed yet);
- for ``fix``: correct the ``question``, ``answer`` or ``choices`` cells in place (choices
  separated by `` | ``);
- ``reviewer_note``: anything worth keeping.

``import`` turns a filled-in sheet into lines of ``review-decisions.jsonl`` next to the bank;
``decide`` records decisions from the command line. A later decision on the same question
replaces an earlier one. ``apply_decisions`` is what readers of the bank use (the tracer does):
rejected questions are left out, fixed ones carry the teacher's wording and answer.

    python -m eduagent_kg.question_bank.review import data/g4t1/question_bank/review.csv --reviewer "Ms Mona"
    python -m eduagent_kg.question_bank.review decide --bank data/g4t1/question_bank --reviewer me \\
        --approve question:... --reject question:... --fix question:... --answer 7
    python -m eduagent_kg.question_bank.review status --bank data/g4t1/question_bank
"""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from eduagent_kg.console import configure_utf8_stdout

from .schemas import AnswerSource, Question

DECISIONS_FILE = "review-decisions.jsonl"
STATUSES = {"approve": "approved", "approved": "approved", "fix": "fixed", "fixed": "fixed",
            "reject": "rejected", "rejected": "rejected"}


class Decision(BaseModel):
    question_id: str
    status: str = Field(description="approved, fixed or rejected")
    question: str | None = None
    answer: str | None = None
    choices: list[str] | None = None
    note: str = ""
    reviewer: str
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def read_decisions(bank_dir: Path) -> dict[str, Decision]:
    """The latest decision per question."""
    path = Path(bank_dir) / DECISIONS_FILE
    latest: dict[str, Decision] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                decision = Decision.model_validate_json(line)
                latest[decision.question_id] = decision
    return latest


def append_decisions(bank_dir: Path, decisions: list[Decision]) -> None:
    path = Path(bank_dir) / DECISIONS_FILE
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for decision in decisions:
            handle.write(decision.model_dump_json() + "\n")


def apply_decisions(questions: list[Question], decisions: dict[str, Decision]) -> list[Question]:
    """Rejected questions left out; fixed ones with the teacher's wording; review_status set."""
    out = []
    for question in questions:
        decision = decisions.get(question.question_id)
        if decision is None:
            out.append(question)
            continue
        if decision.status == "rejected":
            continue
        update: dict = {"review_status": decision.status}
        if decision.question is not None:
            update["question"] = decision.question
        if decision.choices is not None:
            update["choices"] = decision.choices
        if decision.answer is not None and decision.answer != question.answer:
            update.update(answer=decision.answer, answer_source=AnswerSource.REVIEWER)
        out.append(question.model_copy(update=update))
    return out


def load_questions(path: Path) -> list[Question]:
    return [Question.model_validate_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def import_sheet(sheet: Path, reviewer: str) -> tuple[list[Decision], list[str]]:
    """Decisions from a filled-in review sheet, and problems with rows that were skipped."""
    bank_dir = Path(sheet).parent
    known = {}
    for name in ("question-bank.jsonl", "generated-questions.jsonl"):
        if (bank_dir / name).is_file():
            known.update({q.question_id: q for q in load_questions(bank_dir / name)})
    decisions, problems = [], []
    with Path(sheet).open(encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            raw = (row.get("review_status") or "").strip().lower()
            if not raw:
                continue
            status = STATUSES.get(raw)
            question = known.get((row.get("question_id") or "").strip())
            if status is None:
                problems.append(f"row {number}: unknown review_status {raw!r} (use approve, fix or reject)")
                continue
            if question is None:
                problems.append(f"row {number}: question_id not in the bank")
                continue
            decision = Decision(question_id=question.question_id, status=status, reviewer=reviewer,
                                note=(row.get("reviewer_note") or "").strip())
            text, answer = (row.get("question") or "").strip(), (row.get("answer") or "").strip()
            choices = [c.strip() for c in (row.get("choices") or "").split("|") if c.strip()]
            if text and text != question.question:
                decision.question = text
            if answer and answer != question.answer:
                decision.answer = answer
            if choices and choices != question.choices:
                decision.choices = choices
            if status == "fixed" and decision.question is decision.answer is decision.choices is None:
                problems.append(f"row {number}: marked fix but nothing was changed; recorded as approved")
                decision.status = "approved"
            if decision.answer and decision.choices is None and question.choices \
                    and decision.answer not in question.choices:
                problems.append(f"row {number}: the new answer is not one of the options")
                continue
            decisions.append(decision)
    return decisions, problems


def status_report(bank_dir: Path) -> dict:
    bank_dir = Path(bank_dir)
    decisions = read_decisions(bank_dir)
    report = {}
    for name in ("question-bank.jsonl", "generated-questions.jsonl"):
        if (bank_dir / name).is_file():
            ids = [q.question_id for q in load_questions(bank_dir / name)]
            counts = Counter(decisions[i].status if i in decisions else "unreviewed" for i in ids)
            report[name] = dict(counts)
    return report


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Record teachers' decisions on questions.")
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("import", help="Read a filled-in review sheet")
    sheet.add_argument("sheet", type=Path)
    sheet.add_argument("--reviewer", required=True)
    decide = commands.add_parser("decide", help="Record decisions by question id")
    decide.add_argument("--bank", type=Path, required=True, help="The book's question_bank folder")
    decide.add_argument("--reviewer", required=True)
    decide.add_argument("--approve", nargs="*", default=[])
    decide.add_argument("--reject", nargs="*", default=[])
    decide.add_argument("--fix", help="One question id to correct")
    decide.add_argument("--question", help="With --fix: the corrected wording")
    decide.add_argument("--answer", help="With --fix: the corrected answer")
    decide.add_argument("--choices", help="With --fix: the corrected options, separated by |")
    decide.add_argument("--note", default="")
    status = commands.add_parser("status", help="How many questions are approved, fixed, rejected")
    status.add_argument("--bank", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "status":
        print(json.dumps(status_report(args.bank), indent=2))
        return 0
    if args.command == "import":
        decisions, problems = import_sheet(args.sheet, args.reviewer)
        bank_dir = args.sheet.parent
    else:
        bank_dir, problems = args.bank, []
        known = set()
        for name in ("question-bank.jsonl", "generated-questions.jsonl"):
            if (bank_dir / name).is_file():
                known |= {q.question_id for q in load_questions(bank_dir / name)}
        decisions = [Decision(question_id=i, status="approved", reviewer=args.reviewer, note=args.note)
                     for i in args.approve]
        decisions += [Decision(question_id=i, status="rejected", reviewer=args.reviewer, note=args.note)
                      for i in args.reject]
        if args.fix:
            choices = [c.strip() for c in args.choices.split("|")] if args.choices else None
            decisions.append(Decision(question_id=args.fix, status="fixed", question=args.question,
                                      answer=args.answer, choices=choices, reviewer=args.reviewer, note=args.note))
        unknown = [d.question_id for d in decisions if d.question_id not in known]
        if unknown:
            print("Not in the bank, nothing recorded:", *unknown, sep="\n  ")
            return 2
    for problem in problems:
        print("SKIPPED", problem)
    append_decisions(bank_dir, decisions)
    print(f"{len(decisions)} decisions recorded in {Path(bank_dir) / DECISIONS_FILE}")
    print(json.dumps(status_report(bank_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
