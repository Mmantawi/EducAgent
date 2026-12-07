import csv
import json
import shutil
import tempfile
import unittest
import unittest.mock
from fractions import Fraction
from pathlib import Path

from eduagent_kg.extraction.provider import TransientProviderError
from eduagent_kg.question_bank.assemble import assemble_questions, is_kt_ready, load_lesson_skills
from eduagent_kg.question_bank.checks import (
    evaluate_expression, format_number, is_calculation, numbers_missing_from, parse_number, quote_match,
)
from eduagent_kg.question_bank.cli import main as question_bank_main
from eduagent_kg.question_bank.model import parse_questions, response_schema
from eduagent_kg.question_bank.prompt import build_question_prompt
from eduagent_kg.question_bank.schemas import AnswerCheck, AnswerSource, QuestionDraft, SkillRef
from eduagent_kg.schemas.documents import TextbookSection

TEXT = (
    "Lesson 3 Multiplying Decimals\nLearning Targets\n• I can multiply decimals.\n"
    "Practice\n1. 1.3 × 6.8 =\n2. Mona buys 3 pens for 2.25 LE each. How much does she pay?\n"
    "3. Which is greater, 0.5 or 0.45? Answer: 0.5\n4. Explain your thinking to a Shoulder Partner.\n"
    "5. Shade the grid to show 0.3."
)
SECTION = TextbookSection.model_validate({
    "grade": 5, "subject": "mathematics", "original_language": "en", "section_id": "sec:one",
    "document_id": "doc", "book_id": "book", "heading": "Lesson 3 Multiplying Decimals",
    "heading_path": ["Unit 1", "Lesson 3 Multiplying Decimals"], "page_start": 20, "page_end": 21,
    "text": TEXT,
})
SKILLS = [SkillRef(canonical_id="skill:mult", name="Multiply decimals", node_type="Skill"),
          SkillRef(canonical_id="concept:compare", name="Comparing decimals", node_type="Concept")]


def draft(**fields) -> dict:
    base = {"source_text": "1. 1.3 × 6.8 =", "question": "What is 1.3 × 6.8?", "answer_type": "number",
            "choices": [], "answer": "8.84", "answer_in_text": False, "expression": "1.3 × 6.8",
            "kind": "exercise", "needs_figure": False, "skill_ids": ["S1"]}
    return {**base, **fields}


MODEL_ANSWER = {"questions": [
    draft(),
    draft(source_text="Mona buys 3 pens for 2.25 LE each. How much does she pay?",
          question="Mona buys 3 pens for 2.25 LE each. How much does she pay?", answer="", expression="3 × 2.25"),
    draft(source_text="Which is greater, 0.5 or 0.45?", question="Which is greater, 0.5 or 0.45?",
          answer_type="multiple_choice", choices=["0.5", "0.45"], answer="0.5", answer_in_text=True,
          expression="", skill_ids=["S2"]),
    draft(source_text="Explain your thinking to a Shoulder Partner.", question="Explain how you multiplied.",
          answer_type="open", answer="", expression="", kind="class_activity", skill_ids=[]),
    draft(source_text="Shade the grid to show 0.3.", question="Shade a grid to show 0.3.", answer_type="open",
          answer="", expression="", needs_figure=True),
    draft(source_text="Find the area of the park in square meters.", question="Find the area of the park."),
]}


class FakeModel:
    model_name = "fake"

    def __init__(self, answer=MODEL_ANSWER, failures: int = 0):
        self.answer, self.failures, self.calls = answer, failures, 0

    def ask(self, prompt, skill_count):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise TransientProviderError("busy")
        return json.dumps(self.answer), []


class CheckTests(unittest.TestCase):
    def test_expressions(self):
        self.assertEqual(evaluate_expression("1.3 × 6.8"), Fraction("8.84"))
        self.assertEqual(evaluate_expression("(45 - 9) ÷ 4 ="), 9)
        self.assertEqual(evaluate_expression("1,000 x 0.25"), 250)
        self.assertEqual(evaluate_expression("١٫٥ + ٢"), Fraction("3.5"))
        for bad in ("", "2 ** 10", "__import__('os')", "5 / 0", "3:30", "half of 8"):
            self.assertIsNone(evaluate_expression(bad), bad)

    def test_parse_and_format_numbers(self):
        self.assertEqual(parse_number("الناتج ٨٫٨٤"), Fraction("8.84"))
        self.assertEqual(parse_number("12 cm"), 12)
        self.assertEqual(parse_number("3/4"), Fraction(3, 4))
        self.assertEqual(parse_number("1 1/2"), Fraction(3, 2))
        self.assertIsNone(parse_number("8 R 2"))
        self.assertEqual(format_number(Fraction("6.750")), "6.75")
        self.assertEqual(format_number(Fraction(1, 3)), "1/3")
        self.assertEqual(format_number(Fraction(12)), "12")

    def test_quote_match_tolerates_ocr_noise(self):
        self.assertEqual(quote_match("which is GREATER,  0.5 or 0.45?", TEXT), "exact")
        self.assertEqual(quote_match("Which is greater 0.5 or 0.45", "Which is greater, 0.5 or 0.45?"), "approximate")
        self.assertEqual(quote_match("I can multiply decimals now", TEXT + " now"), "approximate")
        self.assertIsNone(quote_match("Find the area of the park", TEXT))

    def test_bare_number_is_not_a_calculation(self):
        self.assertTrue(is_calculation("1.3 × 6.8") and is_calculation("(45 - 9) ÷ 4"))
        for not_calc in ("5", "8.84", "-3", "1,000", ""):
            self.assertFalse(is_calculation(not_calc), not_calc)
        bare = QuestionDraft.model_validate(draft(source_text="1. 1.3 × 6.8 =", expression="8.84"))
        [question], _ = assemble_questions(SECTION, [bare], SKILLS, model="fake")
        self.assertEqual((question.answer_check, question.expression), (AnswerCheck.NOT_CHECKED, ""))

    def test_prompt_has_no_control_characters(self):
        prompt = build_question_prompt(SECTION, SKILLS, {})
        self.assertIn("\\boxed", prompt)
        self.assertFalse(any(ord(c) < 32 and c not in "\n\t" for c in prompt))

    def test_ocr_junk_runs_are_shortened_in_the_prompt(self):
        junk = SECTION.model_copy(update={"text": TEXT + "\n800 ÷ 0.01 = " + "兩" * 752})
        prompt = build_question_prompt(junk, SKILLS, {})
        self.assertNotIn("兩" * 4, prompt)
        self.assertIn("800 ÷ 0.01 = 兩兩兩", prompt)
        self.assertIn("1. 1.3 × 6.8 =", prompt)  # normal text untouched

    def test_numbers_not_in_question(self):
        self.assertEqual(numbers_missing_from("3 × 100", "Convert 3 m to cm"), ["100"])
        self.assertEqual(numbers_missing_from("3 × 2.25", "3 pens for 2.25 LE"), [])


class AssembleTests(unittest.TestCase):
    def setUp(self):
        warnings: list[str] = []
        self.drafts = parse_questions(json.dumps(MODEL_ANSWER), warnings)
        self.questions, self.dropped = assemble_questions(SECTION, self.drafts, SKILLS, model="fake")

    def test_ungrounded_question_dropped(self):
        self.assertEqual(len(self.questions), 5)
        self.assertEqual(len(self.dropped), 1)
        self.assertIn("not in the lesson", self.dropped[0])

    def test_arithmetic_verified_and_computed(self):
        first, pens = self.questions[0], self.questions[1]
        self.assertEqual(first.answer_check, AnswerCheck.VERIFIED)
        self.assertEqual((pens.answer, pens.answer_source), ("6.75", AnswerSource.COMPUTED))
        self.assertTrue(is_kt_ready(first) and is_kt_ready(pens))

    def test_mismatch_is_not_gradable(self):
        wrong = QuestionDraft.model_validate(draft(answer="8.48"))
        [question], _ = assemble_questions(SECTION, [wrong], SKILLS, model="fake")
        self.assertEqual(question.answer_check, AnswerCheck.MISMATCH)
        self.assertFalse(question.gradable)

    def test_skills_answers_and_flags(self):
        choice, talk, shade = self.questions[2], self.questions[3], self.questions[4]
        self.assertEqual([s.canonical_id for s in choice.skills], ["concept:compare"])
        self.assertEqual(choice.answer_source, AnswerSource.TEXTBOOK)
        self.assertFalse(is_kt_ready(talk))
        self.assertIn("No skill tagged", talk.warnings)
        self.assertFalse(shade.gradable)
        self.assertTrue(shade.needs_figure)

    def test_unknown_skill_and_duplicate(self):
        repeated = [QuestionDraft.model_validate(draft(skill_ids=["S9"])), QuestionDraft.model_validate(draft())]
        questions, dropped = assemble_questions(SECTION, repeated, SKILLS, model="fake")
        self.assertEqual(len(questions), 1)
        self.assertIn("Unknown skill id 'S9' ignored", questions[0].warnings)
        self.assertIn("repeats", dropped[0])

    def test_ids_are_stable(self):
        again, _ = assemble_questions(SECTION, self.drafts, SKILLS, model="fake")
        self.assertEqual([q.question_id for q in again], [q.question_id for q in self.questions])
        self.assertEqual(len({q.question_id for q in again}), len(again))


class ModelOutputTests(unittest.TestCase):
    def test_bad_items_dropped(self):
        warnings: list[str] = []
        drafts = parse_questions("```json\n" + json.dumps({"questions": [draft(), {"question": "x"}]}) + "\n```",
                                 warnings)
        self.assertEqual(len(drafts), 1)
        self.assertTrue(warnings and warnings[0].startswith("Dropped question 2"))

    def test_unescaped_latex_is_repaired(self):
        # The model wrote \boxed and \times without doubling the backslash: JSON reads \b and \t.
        raw = '{"questions": [' + json.dumps(draft()).replace(
            '"1. 1.3 \\u00d7 6.8 ="', '"$6 \\times 3 = \\boxed{6}$"') + ']}'
        [parsed] = parse_questions(raw, [])
        self.assertEqual(parsed.source_text, "$6 \\times 3 = \\boxed{6}$")
        self.assertEqual(quote_match(parsed.source_text, "so $6 \\times 3 = \\boxed{6}$ here"), "exact")
        [kept] = parse_questions(json.dumps({"questions": [draft(question="Line one\nthe next")]}), [])
        self.assertEqual(kept.question, "Line one\nthe next")  # real newlines stay

    def test_schema_limits_skill_ids(self):
        schema = response_schema(2)
        item = schema["properties"]["questions"]["items"]
        self.assertEqual(item["properties"]["skill_ids"]["items"]["enum"], ["S1", "S2"])
        self.assertEqual(set(item["required"]), set(item["properties"]))
        self.assertEqual(response_schema(0)["properties"]["questions"]["items"]["properties"]["skill_ids"]["maxItems"], 0)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        row = SECTION.model_dump(mode="json")
        empty = {**row, "section_id": "sec:two", "heading": "Review", "heading_path": ["Review"], "text": "Review"}
        self.sections = self.root / "sections.jsonl"
        self.sections.write_text(json.dumps(row) + "\n" + json.dumps(empty) + "\n", encoding="utf-8")
        node = lambda cid, name, kind: {"canonical_id": cid, "node_type": kind, "name": name,  # noqa: E731
                                        "description": f"{name}.", "provenance": [{"section_id": "sec:one"}]}
        self.graph = self.root / "graph.json"
        self.graph.write_text(json.dumps({"nodes": [
            node("concept:compare", "Comparing decimals", "Concept"), node("skill:mult", "Multiply decimals", "Skill"),
            node("skill:round", "Round decimals", "Skill"),
            {"canonical_id": "lesson:x", "node_type": "Lesson", "name": "x", "provenance": [{"section_id": "sec:one"}]},
        ]}), encoding="utf-8")

    def run_cli(self, model, *extra):
        args = ["--sections", str(self.sections), "--graph", str(self.graph), "--output", str(self.root / "out"), *extra]
        return question_bank_main(args, model=model)

    def test_lesson_skills_put_skills_first(self):
        skills, descriptions = load_lesson_skills(self.graph)
        self.assertEqual([s.name for s in skills["sec:one"]], ["Multiply decimals", "Round decimals", "Comparing decimals"])
        self.assertEqual(descriptions["skill:mult"], "Multiply decimals.")

    def test_run_writes_bank_report_and_review_sheet_then_reuses_cache(self):
        model = FakeModel(failures=1)
        with unittest.mock.patch("time.sleep"):
            self.assertEqual(self.run_cli(model), 0)
        out = self.root / "out"
        rows = [json.loads(line) for line in (out / "question-bank.jsonl").read_text(encoding="utf-8").splitlines()]
        # The fake gives both lessons the same answer; its quotes aren't in "Review", so all drop there.
        self.assertEqual(len(rows), 5)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["questions"], report["lessons_failed"], report["dropped"]), (5, 0, 7))
        self.assertEqual(report["skills_without_kt_ready_questions"], ["Comparing decimals"])  # S2 is Round here
        with (out / "review.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 5)
        calls = model.calls
        self.assertEqual(self.run_cli(model), 0)
        self.assertEqual(model.calls, calls)  # saved answers reused
        self.assertTrue(all(s["cached"] for s in json.loads((out / "report.json").read_text(encoding="utf-8"))["sections"]))

    def test_bad_model_output_fails_only_that_lesson(self):
        class Broken(FakeModel):
            def ask(self, prompt, skill_count):
                return ("not json" if "Lesson 3" in prompt else json.dumps({"questions": []})), []

        self.assertEqual(self.run_cli(Broken()), 1)
        report = json.loads((self.root / "out" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["lessons_failed"], 1)
        self.assertTrue((self.root / "out" / "errors").is_dir())


if __name__ == "__main__":
    unittest.main()
