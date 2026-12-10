import json
import tempfile
import unittest
from pathlib import Path

from eduagent_kg.question_bank.schemas import Question
from eduagent_kg.tracing.attempts import AttemptLog
from eduagent_kg.tracing.bkt import BKTParams, predict_correct, update
from eduagent_kg.tracing.cli import main as tracing_main
from eduagent_kg.tracing.tracer import Course, KnowledgeTracer, grade, load_prerequisites, params_for

PLACE = {"canonical_id": "skill:place", "name": "Place value", "node_type": "Skill"}
ROUND = {"canonical_id": "skill:round", "name": "Round numbers", "node_type": "Skill"}


def question(qid: str, text: str, answer: str, skills: list[dict], **fields) -> Question:
    base = {
        "grade": 4, "subject": "mathematics", "original_language": "en", "question_id": qid, "book_id": "book",
        "document_id": "doc", "section_id": "sec", "lesson": "Lesson 1", "heading_path": ["Lesson 1"],
        "page_start": 1, "page_end": 1, "position": 1, "source_text": text, "question": text,
        "answer_type": "number", "choices": [], "answer": answer, "answer_source": "model",
        "answer_check": "verified", "kind": "exercise", "needs_figure": False, "gradable": True,
        "skills": skills, "quote_match": "exact", "model": "fake", "prompt_version": "v",
    }
    return Question.model_validate({**base, **fields})


QUESTIONS = [
    question("p1", "What digit is in the tens place of 47?", "4", [PLACE]),
    question("p2", "What digit is in the ones place of 47?", "7", [PLACE]),
    question("r1", "Round 7,578 to the nearest thousand.", "8,000", [ROUND]),
    question("r2", "Round 234,432 to the nearest thousand.", "234,000", [ROUND]),
    question("r3", "Round 290,290 to the nearest ten thousand.", "290,000", [ROUND]),
    question("r4", "Round 5,367,544 to the nearest million.", "5,000,000", [ROUND]),
    question("c1", "Compare 47 and 74.", "<", [PLACE], answer_type="short_text"),
    question("m1", "Which is 10 times 1?", "10", [PLACE], answer_type="multiple_choice",
             choices=["1", "10", "100", "1000"]),
    question("x1", "Explain rounding.", "", [ROUND], answer_type="open", gradable=False),
    question("x2", "Round the number on the line.", "50", [ROUND], needs_figure=True),
    question("x3", "What is known?", "the price of each item and the total", [ROUND], answer_type="short_text"),
]
PREREQS = {"skill:round": {"skill:place"}}


class BKTTests(unittest.TestCase):
    def test_worked_example(self):
        params = BKTParams(prior=0.25, learn=0.15, guess=0.10, slip=0.10)
        p = params.prior
        steps = []
        for correct in (True, False, True, True):
            p = update(p, correct, params)
            steps.append(round(p, 2))
        self.assertEqual(steps, [0.79, 0.40, 0.88, 0.99])

    def test_right_raises_wrong_lowers(self):
        params = BKTParams()
        self.assertGreater(update(0.5, True, params), 0.5)
        self.assertLess(update(0.5, False, params), 0.5)
        self.assertAlmostEqual(predict_correct(1.0, params), 1 - params.slip)

    def test_caps(self):
        with self.assertRaises(ValueError):
            BKTParams(guess=0.5)
        with self.assertRaises(ValueError):
            BKTParams(slip=0.3)


class CourseTests(unittest.TestCase):
    def test_only_auto_gradable_questions(self):
        course = Course(QUESTIONS, PREREQS)
        self.assertEqual(set(course.questions), {"p1", "p2", "r1", "r2", "r3", "r4", "c1", "m1"})
        self.assertEqual(course.skill_order, ["skill:place", "skill:round"])

    def test_guess_by_answer_type(self):
        course = Course(QUESTIONS)
        self.assertAlmostEqual(params_for(course.questions["r1"]).guess, 0.05)
        self.assertAlmostEqual(params_for(course.questions["m1"]).guess, 0.25)
        self.assertAlmostEqual(params_for(course.questions["c1"]).guess, 0.30)  # 1/3, capped

    def test_grade(self):
        course = Course(QUESTIONS)
        self.assertTrue(grade(course.questions["r1"], "8000"))
        self.assertTrue(grade(course.questions["r1"], " 8,000 "))
        self.assertFalse(grade(course.questions["r1"], "7,000"))
        self.assertFalse(grade(course.questions["r1"], ""))
        self.assertTrue(grade(course.questions["c1"], "<"))
        self.assertTrue(grade(course.questions["m1"], "10"))

    def test_prerequisites_lesson_links_and_strong_book_links(self):
        def link(source, target, kind="PREREQUISITE_FOR", **fields):
            return {"relationship_type": kind, "source_canonical_id": source, "target_canonical_id": target, **fields}
        graph = {
            "relationships": [
                link("a", "b", review_status="unreviewed"),
                link("c", "b", kind="USES"),
                link("x", "b", review_status="rejected"),
            ],
            "candidate_relationships": [
                link("d", "b", review_status="candidate", strength=9),
                link("e", "b", review_status="candidate", strength=7),
                link("f", "b", review_status="approved", strength=6),
                link("g", "b", review_status="rejected", strength=10),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.json"
            path.write_text(json.dumps(graph), encoding="utf-8")
            self.assertEqual(load_prerequisites(path), {"b": {"a", "d", "f"}})
            self.assertEqual(load_prerequisites(path, min_strength=11), {"b": {"a", "f"}})


class TracerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = AttemptLog(Path(self.tmp.name) / "attempts.jsonl")
        self.tracer = KnowledgeTracer(Course(QUESTIONS, PREREQS), self.log)

    def tearDown(self):
        self.tmp.cleanup()

    def test_starts_with_first_skill_in_order(self):
        self.assertEqual(self.tracer.next_question("s1").question_id, "p1")

    def test_mastery_moves_on(self):
        for qid, given in [("p1", "4"), ("p2", "7"), ("c1", "<")]:
            self.tracer.answer("s1", qid, given)
        self.assertTrue(self.tracer.mastered("s1", "skill:place"))
        self.assertEqual(self.tracer.next_skill("s1"), "skill:round")

    def test_wrong_prerequisite_lowers_dependent_and_comes_first(self):
        self.tracer.answer("s1", "p1", "9")
        self.assertLess(self.tracer.get("s1", "skill:round"), 0.25)
        self.assertEqual(self.tracer.next_skill("s1"), "skill:place")

    def test_right_answer_raises_prerequisite(self):
        self.tracer.answer("s1", "r1", "8000")
        self.assertGreater(self.tracer.get("s1", "skill:place"), 0.25)

    def test_without_prerequisites_other_skills_stay_at_prior(self):
        tracer = KnowledgeTracer(Course(QUESTIONS, PREREQS), use_prerequisites=False)
        tracer.answer("s1", "r1", "8000")
        self.assertAlmostEqual(tracer.get("s1", "skill:place"), 0.25)

    def test_log_replays_to_same_state(self):
        self.tracer.answer("s1", "p1", "4")
        self.tracer.answer("s1", "r1", "7000")
        lines = self.log.read()
        self.assertEqual([a.correct for a in lines], [True, False])
        self.assertEqual(lines[1].skill_ids, ["skill:round"])
        replayed = KnowledgeTracer(Course(QUESTIONS, PREREQS), self.log)
        self.assertEqual(replayed.mastery, self.tracer.mastery)
        self.assertEqual(replayed.answered, self.tracer.answered)

    def test_report_in_teaching_order(self):
        self.tracer.answer("s1", "r1", "8000")
        self.tracer.answer("s1", "p1", "4")
        self.assertEqual([r["skill"] for r in self.tracer.report("s1")], ["Place value", "Round numbers"])


class CliTests(unittest.TestCase):
    def test_practise_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            bank.mkdir()
            (bank / "question-bank.jsonl").write_text(
                "\n".join(q.model_dump_json() for q in QUESTIONS), encoding="utf-8")
            graph = Path(tmp) / "graph.json"
            graph.write_text(json.dumps({"relationships": []}), encoding="utf-8")
            answers = iter(["4", "7", "q"])
            from eduagent_kg.tracing import cli
            original = cli.BOOKS
            cli.BOOKS = {"t": ("unused", str(graph), str(bank))}
            try:
                tracing_main(["--book", "t", "--student", "s1"], ask=lambda _: next(answers))
            finally:
                cli.BOOKS = original
            self.assertEqual(len(AttemptLog(Path(tmp) / "attempts.jsonl").read()), 2)


if __name__ == "__main__":
    unittest.main()
