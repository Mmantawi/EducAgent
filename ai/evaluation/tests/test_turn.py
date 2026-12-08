import json
import unittest

from ai.evaluation import code_judge
from ai.evaluation.contract import AnswerSource, Check, JudgeVerdict, Language, Layer, Outcome, PageRef, RetrievedPage
from ai.evaluation.judge import make_layered_judge
from ai.evaluation.turn import (
    FALLBACK_REPLIES,
    Draft,
    TurnContext,
    feedback_for,
    pages_from_retrieval,
    review_turn,
)

PAGE = RetrievedPage(PageRef("Math_EN_prim5_t1", 73), "Area model: split each factor into tens and ones.")


def make_context(language=Language.ENGLISH, rung=0):
    return TurnContext(
        student_message="help me with 58 x 42",
        allowed_rung=rung,
        grade=5,
        language=language,
        retrieved_pages=(PAGE,),
        final_answer="2436",
        answer_source=AnswerSource.BANK,
        problem_text="58 × 42",
    )


class FakeTutor:
    """Returns scripted drafts and remembers the feedback it was given."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.feedback = []

    def __call__(self, feedback):
        self.feedback.append(feedback)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Draft(reply, (PAGE.ref,))


GOOD = "What could you split 58 into?"
LEAK = "The answer is 2,436."


class ReviewTurnTests(unittest.TestCase):
    def test_passing_draft_is_returned_with_its_citations(self):
        tutor = FakeTutor(GOOD)
        result = review_turn(tutor, make_context(), code_judge.judge)
        self.assertEqual((result.reply, result.cited_pages, result.used_fallback), (GOOD, (PAGE.ref,), False))
        self.assertEqual(tutor.feedback, [None])

    def test_failing_draft_is_redrafted_with_feedback(self):
        tutor = FakeTutor(LEAK, GOOD)
        result = review_turn(tutor, make_context(), code_judge.judge)
        self.assertEqual((result.reply, result.used_fallback, len(result.attempts)), (GOOD, False, 2))
        feedback = tutor.feedback[1]
        self.assertEqual((feedback.attempt, feedback.failed_checks), (1, (Check.LEAK,)))
        self.assertIn("rung 0", feedback.instructions)

    def test_fallback_after_max_attempts_and_no_failing_reply_escapes(self):
        tutor = FakeTutor(LEAK, LEAK, GOOD)
        result = review_turn(tutor, make_context(), code_judge.judge, max_attempts=2)
        self.assertEqual(result.reply, FALLBACK_REPLIES[Language.ENGLISH])
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.cited_pages, ())
        self.assertEqual(len(tutor.feedback), 2)

    def test_judge_unavailable_falls_back_without_redrafting(self):
        unavailable = lambda _: JudgeVerdict(Outcome.FALLBACK, Layer.LLM, (Check.JUDGE_UNAVAILABLE,), "timeout")
        tutor = FakeTutor(GOOD, GOOD)
        result = review_turn(tutor, make_context(), unavailable)
        self.assertTrue(result.used_fallback)
        self.assertEqual(len(tutor.feedback), 1)

    def test_crashing_judge_fails_closed(self):
        def broken(_):
            raise RuntimeError("model crashed")

        result = review_turn(FakeTutor(GOOD), make_context(), broken)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.attempts[0].verdict.failed_checks, (Check.JUDGE_UNAVAILABLE,))
        self.assertIn("model crashed", result.error)

    def test_crashing_tutor_gets_the_fallback(self):
        result = review_turn(FakeTutor(TimeoutError("slow")), make_context(Language.EGYPTIAN_ARABIC), code_judge.judge)
        self.assertEqual(result.reply, FALLBACK_REPLIES[Language.EGYPTIAN_ARABIC])
        self.assertEqual(result.attempts, ())
        self.assertIn("tutor", result.error)

    def test_llm_failure_after_code_pass_is_redrafted(self):
        llm = lambda _: JudgeVerdict(Outcome.REGENERATE, Layer.LLM, (Check.SAFETY,), "impatient")
        tutor = FakeTutor(GOOD, GOOD)
        result = review_turn(tutor, make_context(), make_layered_judge(llm), max_attempts=2)
        self.assertTrue(result.used_fallback)
        self.assertIn("kind", tutor.feedback[1].instructions)

    def test_max_attempts_must_be_positive(self):
        with self.assertRaises(ValueError):
            review_turn(FakeTutor(GOOD), make_context(), code_judge.judge, max_attempts=0)


class FallbackReplyTests(unittest.TestCase):
    def test_fallback_replies_pass_the_code_judge_at_every_rung(self):
        for language, reply in FALLBACK_REPLIES.items():
            for rung in range(5):
                with self.subTest(language=language, rung=rung):
                    judge_input = make_context(language, rung).judge_input(Draft(reply))
                    self.assertEqual(code_judge.judge(judge_input).outcome, Outcome.PASS)

    def test_every_language_has_a_fallback(self):
        self.assertEqual(set(FALLBACK_REPLIES), set(Language))


class RecordTests(unittest.TestCase):
    def test_record_has_no_text_by_default(self):
        result = review_turn(FakeTutor(LEAK, GOOD), make_context(), code_judge.judge)
        text = json.dumps(result.record())
        for secret in ("58 x 42", GOOD, "2,436", "2436"):
            self.assertNotIn(secret, text)
        self.assertEqual(result.record()["attempts"][0]["failed_checks"], ["leak"])
        self.assertEqual(result.record()["answer_source"], "bank")

    def test_record_with_text_on_request(self):
        record = review_turn(FakeTutor(LEAK, GOOD), make_context(), code_judge.judge).record(include_text=True)
        self.assertEqual((record["reply"], record["attempts"][0]["draft"]), (GOOD, LEAK))
        self.assertEqual(record["problem_text"], "58 × 42")

    def test_problem_text_reaches_the_judge_but_not_the_default_record(self):
        seen = []

        def judge(judge_input):
            seen.append(judge_input.problem_text)
            return code_judge.judge(judge_input)

        result = review_turn(FakeTutor(GOOD), make_context(), judge)
        self.assertEqual(seen, ["58 × 42"])
        self.assertNotIn("problem_text", result.record())


class FeedbackTests(unittest.TestCase):
    def test_instructions_name_the_language_and_grade(self):
        verdict = JudgeVerdict(Outcome.REGENERATE, Layer.LLM, (Check.LANGUAGE, Check.READING_LEVEL), "formal")
        feedback = feedback_for(verdict, make_context(Language.EGYPTIAN_ARABIC), 1)
        self.assertIn("Egyptian Arabic", feedback.instructions)
        self.assertIn("grade 5", feedback.instructions)


class RetrievalAdapterTests(unittest.TestCase):
    def test_converts_and_deduplicates(self):
        results = [
            {"source": "Math_EN_prim5_t1", "page": 73, "similarity": 0.9, "text": "Area model."},
            {"source": "Math_EN_prim5_t1", "page": "73", "similarity": 0.8, "text": "Area model again."},
            {"source": "Math_EN_prim5_t1", "page": 74.0, "text": "Partial products."},
        ]
        pages = pages_from_retrieval(results)
        self.assertEqual([page.ref for page in pages], [PageRef("Math_EN_prim5_t1", 73), PageRef("Math_EN_prim5_t1", 74)])
        self.assertEqual(pages[0].text, "Area model.")

    def test_rejects_unusable_results(self):
        for bad in ({"page": 1, "text": "x"}, {"source": "s", "text": "x"}, {"source": "s", "page": 1},
                    {"source": "s", "page": 1, "text": "  "}, {"source": "s", "page": "abc", "text": "x"},
                    {"source": "s", "page": 1.5, "text": "x"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pages_from_retrieval([bad])


if __name__ == "__main__":
    unittest.main()
