import csv
import tempfile
import unittest
from pathlib import Path

from eduagent_kg.question_bank.review import (
    DECISIONS_FILE, Decision, append_decisions, apply_decisions, import_sheet, main as review_main, read_decisions,
)
from eduagent_kg.question_bank.runner import write_review_sheet
from eduagent_kg.question_bank.schemas import AnswerSource, Question
from eduagent_kg.tracing.tracer import Course

SKILL = {"canonical_id": "skill:x", "name": "Add", "node_type": "Skill"}


def q(qid: str, text: str, answer: str, **fields) -> Question:
    base = {"grade": 3, "subject": "mathematics", "original_language": "en", "question_id": qid, "book_id": "b",
            "document_id": "d", "section_id": "s", "lesson": "L", "heading_path": ["L"], "page_start": 1,
            "page_end": 1, "position": 1, "source_text": text, "question": text, "answer_type": "number",
            "answer": answer, "answer_source": "model", "answer_check": "verified", "kind": "exercise",
            "needs_figure": False, "gradable": True, "skills": [SKILL], "quote_match": "exact", "model": "m",
            "prompt_version": "v"}
    return Question.model_validate({**base, **fields})


BANK = [q("q1", "46 ± 13", "59"), q("q2", "Is the multiplication given correct?", "Y"),
        q("q3", "What is 17 × 4?", "68"), q("q4", "Pick 10", "10", answer_type="multiple_choice",
                                            choices=["1", "10"])]


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "question-bank.jsonl").write_text("".join(x.model_dump_json() + "\n" for x in BANK),
                                                      encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def fill_sheet(self, edits: dict[str, dict]) -> Path:
        sheet = self.dir / "review.csv"
        write_review_sheet(sheet, BANK)
        with sheet.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows, fields = list(reader), reader.fieldnames
        for row in rows:
            row.update(edits.get(row["question_id"], {}))
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return sheet

    def test_import_sheet(self):
        sheet = self.fill_sheet({
            "q1": {"review_status": "fix", "question": "46 + 13 = ___", "reviewer_note": "OCR"},
            "q2": {"review_status": "reject"},
            "q3": {"review_status": "Approve"},
            "q4": {"review_status": "fix", "answer": "100"},   # not one of the options
        })
        decisions, problems = import_sheet(sheet, "Ms Mona")
        self.assertEqual([(d.question_id, d.status) for d in decisions],
                         [("q1", "fixed"), ("q2", "rejected"), ("q3", "approved")])
        self.assertEqual(decisions[0].question, "46 + 13 = ___")
        self.assertIsNone(decisions[0].answer)
        self.assertEqual(len(problems), 1)

    def test_apply_and_latest_wins(self):
        append_decisions(self.dir, [Decision(question_id="q3", status="rejected", reviewer="a"),
                                    Decision(question_id="q3", status="fixed", answer="69", reviewer="b"),
                                    Decision(question_id="q2", status="rejected", reviewer="a")])
        decisions = read_decisions(self.dir)
        out = {x.question_id: x for x in apply_decisions(BANK, decisions)}
        self.assertNotIn("q2", out)
        self.assertEqual(out["q3"].answer, "69")
        self.assertEqual(out["q3"].answer_source, AnswerSource.REVIEWER)
        self.assertEqual(out["q3"].review_status, "fixed")
        self.assertEqual(out["q1"].review_status, "unreviewed")

    def test_tracer_uses_decisions(self):
        append_decisions(self.dir, [Decision(question_id="q2", status="rejected", reviewer="a"),
                                    Decision(question_id="q1", status="fixed", question="46 + 13 = ___", reviewer="a")])
        course = Course.load(self.dir / "question-bank.jsonl")
        self.assertNotIn("q2", course.questions)
        self.assertEqual(course.questions["q1"].question, "46 + 13 = ___")

    def test_decide_command(self):
        code = review_main(["decide", "--bank", str(self.dir), "--reviewer", "me", "--approve", "q3",
                            "--reject", "q2", "--fix", "q1", "--question", "46 + 13 = ___"])
        self.assertEqual(code, 0)
        self.assertEqual(len((self.dir / DECISIONS_FILE).read_text(encoding="utf-8").splitlines()), 3)
        self.assertEqual(review_main(["decide", "--bank", str(self.dir), "--reviewer", "me", "--approve", "nope"]), 2)


if __name__ == "__main__":
    unittest.main()
