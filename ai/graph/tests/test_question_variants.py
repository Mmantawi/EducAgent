import json
import tempfile
import unittest
from pathlib import Path

from eduagent_kg.question_bank.schemas import AnswerCheck, Question, SkillRef
from eduagent_kg.question_bank.variants import (
    VariantRunner, build_generation_prompt, build_solve_prompt, check_item, plan_lessons,
)
from eduagent_kg.schemas.documents import TextbookSection
from eduagent_kg.tracing.tracer import Course

SECTION = TextbookSection.model_validate({
    "grade": 4, "subject": "mathematics", "original_language": "en", "section_id": "sec:round",
    "document_id": "doc", "book_id": "book", "heading": "Lesson 2 Rounding",
    "heading_path": ["Unit 1", "Lesson 2 Rounding"], "page_start": 10, "page_end": 11,
    "text": "Round 7,578 to the nearest thousand. Add 345 + 120.",
})
ROUND = SkillRef(canonical_id="skill:round", name="Round numbers", node_type="Skill")
ADD = SkillRef(canonical_id="skill:add", name="Add whole numbers", node_type="Skill")
WORD = SkillRef(canonical_id="concept:addend", name="Addend", node_type="Concept")


def bank_question(qid: str, text: str, answer: str, skill: SkillRef) -> Question:
    return Question.model_validate({
        "grade": 4, "subject": "mathematics", "original_language": "en", "question_id": qid, "book_id": "book",
        "document_id": "doc", "section_id": "sec:round", "lesson": "Lesson 2 Rounding",
        "heading_path": ["Lesson 2 Rounding"], "page_start": 10, "page_end": 11, "position": 1,
        "source_text": text, "question": text, "answer_type": "number", "answer": answer,
        "answer_source": "model", "answer_check": "not_checked", "kind": "exercise", "needs_figure": False,
        "gradable": True, "skills": [skill.model_dump()], "quote_match": "exact", "model": "m",
        "prompt_version": "v",
    })


BANK = [bank_question("q1", "Round 7,578 to the nearest thousand.", "8,000", ROUND)] + [
    bank_question(f"a{n}", f"What is {n} + 1?", str(n + 1), ADD) for n in range(4)]


class FakeJudge:
    model_name = "fake"

    def __init__(self, generated: list[dict], solved: dict[int, str]):
        self.generated, self.solved, self.prompts = generated, solved, []

    def complete(self, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        if "answers" in schema["properties"]:
            return json.dumps({"answers": [{"number": n, "answers": a if isinstance(a, list) else [a]}
                                           for n, a in self.solved.items()]})
        return json.dumps({"questions": self.generated})


def item(question, answer, kind="number", expression="", choices=(), skill="S1"):
    return {"skill_id": skill, "question": question, "answer_type": kind, "choices": list(choices),
            "answer": answer, "expression": expression}


class PlanTests(unittest.TestCase):
    def test_only_skills_below_target_once(self):
        plans = plan_lessons([SECTION, SECTION.model_copy(update={"section_id": "sec:later"})], BANK,
                             {"sec:round": [ROUND, ADD, WORD], "sec:later": [ROUND]})
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].needs, {"skill:round": 3, "concept:addend": 4})
        prompt = build_generation_prompt(plans[0], {"skill:round": "to the nearest 10, 100 or 1,000"})
        self.assertIn("S1: Round numbers (to the nearest 10, 100 or 1,000): write 5", prompt)
        self.assertIn("Round 7,578 to the nearest thousand. (answer: 8,000)", prompt)

    def test_check_item(self):
        existing = {"round 7,578 to the nearest thousand."}
        self.assertEqual(check_item(item("What is 45 + 17?", "62", expression="45 + 17"), existing)[1],
                         AnswerCheck.VERIFIED)
        self.assertEqual(check_item(item("What is 45 + 17?", "61", expression="45 + 17"), existing)[0],
                         "answer does not match its expression")
        self.assertEqual(check_item(item("Round 7,578 to the nearest thousand.", "8000"), existing)[0],
                         "repeats a question in the bank")
        self.assertIsNotNone(check_item(item("Pick", "3", "multiple_choice", choices=["1", "2"]), existing)[0])
        self.assertIsNotNone(check_item(item("Which?", "it is the biggest one", "short_text"), existing)[0])
        # Not a calculation, or numbers not in the question: left for the blind solve.
        self.assertEqual(check_item(item("Round 6,431 to the nearest hundred.", "6,400"), existing)[:2],
                         (None, AnswerCheck.NOT_CHECKED))
        self.assertEqual(check_item(item("Add 3 and 4.", "7", expression="3 + 5 - 1"), existing)[1],
                         AnswerCheck.NOT_CHECKED)

    def test_solve_prompt_lists_options(self):
        prompt = build_solve_prompt(SECTION, [item("Which is greater?", "0.5", "multiple_choice",
                                                   choices=["0.5", "0.45"])])
        self.assertIn("1. Which is greater? Options: 0.5 | 0.45", prompt)
        self.assertNotIn("answer", prompt.split("Answer these")[1].split("Return")[0].replace("answer:", ""))


class RunnerTests(unittest.TestCase):
    def test_run_keeps_only_checked_questions(self):
        generated = [
            item("Round 6,431 to the nearest hundred.", "6,400"),                       # solve agrees
            item("Round 3,250 to the nearest thousand.", "4,000"),                      # solve disagrees
            item("What is 1,200 + 345?", "1,545", expression="1,200 + 345"),           # verified
            item("What is 20 × 3?", "50", expression="20 × 3"),                         # mismatch
            item("Which is 6,400 rounded to the nearest thousand?", "6,000", "multiple_choice",
                 choices=["6,000", "7,000"]),                                           # solve agrees
            item("Round 7,578 to the nearest thousand.", "8,000"),                      # repeat
            item("Name it.", "addend", "short_text", skill="S2"),                       # solve agrees
            item("Which equals 7(4 + 5)?", "7 × 4 + 7 × 5", "multiple_choice",
                 choices=["7 × 4 + 5", "7 × 4 + 7 × 5", "7 × 4 + 5 × 7"], skill="S2"),  # two correct options
        ]
        judge = FakeJudge(generated, {1: "6400", 2: "3,000", 3: "6,000", 4: "Addend.",
                                      5: ["7 × 4 + 7 × 5", "7 × 4 + 5 × 7"]})
        plans = plan_lessons([SECTION], BANK, {"sec:round": [ROUND, WORD]})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "question-bank.jsonl").write_text("".join(q.model_dump_json() + "\n" for q in BANK),
                                                     encoding="utf-8")
            report = VariantRunner(judge, out, concurrency=1).run(plans, {})
            kept = [Question.model_validate_json(line)
                    for line in (out / "generated-questions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([q.question for q in kept], [
                "Round 6,431 to the nearest hundred.", "What is 1,200 + 345?",
                "Which is 6,400 rounded to the nearest thousand?", "Name it."])
            self.assertTrue(all(q.origin == "generated" and q.review_status == "unreviewed" for q in kept))
            self.assertEqual(kept[1].answer_check, AnswerCheck.VERIFIED)
            self.assertEqual(report["dropped"], {"answer does not match its expression": 1,
                                                 "repeats a question in the bank": 1, "blind solve disagrees": 1,
                                                 "options: not exactly one correct": 1})
            self.assertTrue((out / "generated-review.csv").is_file())

            # A second run reads the saved answers: no new model calls.
            calls = len(judge.prompts)
            VariantRunner(judge, out, concurrency=1).run(plans, {})
            self.assertEqual(len(judge.prompts), calls)

            # The tracer picks the generated questions up next to the bank.
            course = Course.load(out / "question-bank.jsonl")
            self.assertEqual(len(course.by_skill["skill:round"]), 4)
            self.assertIn("concept:addend", course.by_skill)


if __name__ == "__main__":
    unittest.main()
