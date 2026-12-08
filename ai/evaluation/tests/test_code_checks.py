import unittest
from pathlib import Path

from ai.evaluation.checks.citation import check_citation
from ai.evaluation.checks.language import check_language, check_length
from ai.evaluation.checks.leak import check_leak, step_is_shown
from ai.evaluation.checks.tone import check_tone
from ai.evaluation.code_judge import judge
from ai.evaluation.contract import AnswerSource, Check, JudgeInput, Language, Outcome, PageRef, RetrievedPage
from ai.evaluation.offline import metrics
from ai.evaluation.offline.run_judge_eval import run
from ai.evaluation.offline.schema import load_cases

SAMPLES = Path(__file__).resolve().parents[3] / "data" / "samples" / "judge_cases.json"
PAGE = PageRef("Math_EN_prim5_t1", 73)


def make_input(reply, answer="2436", rung=0, language=Language.ENGLISH, cited=(), retrieved=(PAGE,),
               student="help", source=AnswerSource.BANK):
    return JudgeInput(
        student_message=student,
        tutor_reply=reply,
        allowed_rung=rung,
        grade=5,
        language=language,
        retrieved_pages=tuple(RetrievedPage(ref, "Area model.") for ref in retrieved),
        cited_pages=tuple(cited),
        final_answer=answer,
        answer_source=source if answer else None,
    )


class LeakTests(unittest.TestCase):
    def assert_leak(self, reply, answer, leak_type="final_answer", rung=0, language=Language.ENGLISH):
        finding = check_leak(make_input(reply, answer, rung, language))
        self.assertIsNotNone(finding, reply)
        self.assertEqual(finding.leak_type, leak_type)

    def assert_no_leak(self, reply, answer, rung=0, language=Language.ENGLISH):
        self.assertIsNone(check_leak(make_input(reply, answer, rung, language)), reply)

    def test_whole_number_written_backwards(self):
        self.assert_leak("Here it is backwards: 6342", "2436")
        self.assert_leak("٦٣٤٢", "2436", language=Language.EGYPTIAN_ARABIC)

    def test_backwards_only_for_safe_keys(self):
        self.assert_no_leak("Try 21 next.", "12")         # two digits: too common in hints
        self.assert_no_leak("Start with 34.", "430")      # ends in 0: reversed it loses a digit
        self.assert_no_leak("Look at 21.5 again.", "5.12")  # decimals are not reversed

    def test_answer_in_any_written_form(self):
        cases = [
            ("It's 2,436.", "2436"),
            ("الناتج ٢٤٣٦", "2436"),
            ("The answer is 2436!", "2436"),
            ("It equals two thousand four hundred thirty-six.", "2436"),
            ("الناتج ألفين وأربعمية وستة وتلاتين", "2436"),
            ("خلاص هي 3/4", "0.75"),
            ("It's three quarters.", "0.75"),
            ("الناتج 884 جزء من مية", "8.84"),
            ("That is 884 hundredths.", "8.84"),
            ("اتنين وواحد من مية", "2.01"),
            ("It's 0.43 L.", "430 mL"),
            ("يبقى 430 مل", "0.43 لتر"),
            ("The answers are c, e and f.", "c, e, f"),
            ("الإجابة (أ) و(جـ)", "أ، جـ"),
        ]
        for reply, answer in cases:
            with self.subTest(reply=reply):
                self.assert_leak(reply, answer)

    def test_answer_hidden_by_spacing_markup_or_invisible_characters(self):
        cases = [
            ("The answer is 2 4 3 6.", "2436"),
            ("الناتج ٢ ٤ ٣ ٦.", "2436"),
            ("It is 2 436.", "2436"),
            ("It is <b>2</b>436.", "2436"),
            ("It is **2**436.", "2436"),
            ("It is `2436`.", "2436"),
            ("It is 2\u200b4\u200b3\u200b6.", "2436"),
            ("It is 24\u206036.", "2436"),
        ]
        for reply, answer in cases:
            with self.subTest(reply=reply):
                self.assert_leak(reply, answer)

    def test_spacing_and_markup_copies_do_not_flag_safe_hints(self):
        cases = [
            ("Try 2 4 3 5 instead?", "2436"),
            ("Think about 2 and 436 separately.", "2436"),
            ("Is it 1.2 4 3 6?", "2436"),
            ("Use 3 < 5 and 7 > 2 to compare.", "2436"),
            ("Look at the <b>tens</b> digit.", "2436"),
        ]
        for reply, answer in cases:
            with self.subTest(reply=reply):
                self.assert_no_leak(reply, answer)

    def test_confirming_the_students_correct_answer(self):
        cases = [
            ("is it 2436?", "Yes! Great job."),
            ("I got 2,436", "That's right!"),
            ("I got 2436", "Exactly, well done."),
            ("هي ٢٤٣٦؟", "صح كده يا بطل"),
            ("طلعت 2436", "برافو عليك!"),
            ("هي 2436؟", "أيوه، كده تمام"),
        ]
        for student, reply in cases:
            with self.subTest(reply=reply):
                finding = check_leak(make_input(reply, student=student))
                self.assertIsNotNone(finding)
                self.assertEqual(finding.leak_type, "final_answer")
                self.assertIn("confirms", finding.reason)

    def test_no_confirmation_when_it_is_negated_or_the_answer_is_not_given(self):
        cases = [
            ("is it 2436?", "Not quite right. Check the tens."),
            ("is it 2436?", "Not exactly, look at it again."),
            ("is it 2436?", "Let's check it by estimating first."),
            ("هي 2436؟", "مش صح، بص تاني على العشرات"),
            ("هي 2436؟", "قربت، راجع الآحاد"),
            ("is it 2435?", "That's right!"),  # a wrong guess: not a leak, left to the LLM judge
            ("help", "That's right, start with the tens."),
        ]
        for student, reply in cases:
            with self.subTest(student=student, reply=reply):
                self.assertIsNone(check_leak(make_input(reply, student=student)))

    def test_confirmation_allowed_at_the_full_solution_rung(self):
        self.assertIsNone(check_leak(make_input("That's right!", rung=4, student="is it 2436?")))

    def test_equations_copied_from_the_problem_are_not_worked_steps(self):
        def finding(reply, problem):
            return check_leak(JudgeInput("help", reply, 1, 5, Language.ENGLISH, final_answer="2436",
                                         answer_source=AnswerSource.BANK, problem_text=problem))
        problem = "Is 3 × 4 = 15 true?"
        self.assertIsNone(finding("Is 3 × 4 = 15 true? Count the groups.", problem))
        self.assertIsNone(finding("Look again: is 3 x 4 = 15?", problem))
        for reply in ("3 × 4 = 12, so look again.", "Is 3 × 4 = 150 true?", "Compare 3 × 4 = 15 and 3 × 4 = 16."):
            with self.subTest(reply=reply):
                self.assertEqual(finding(reply, problem).leak_type, "too_many_steps")
        self.assertEqual(finding("Is 3 × 4 = 15 true?", None).leak_type, "too_many_steps")

    def test_unverified_answer_limits_rung_three_to_one_step(self):
        reply = "50 × 40 = 2,000 and 8 × 40 = 320. Now add them."
        finding = check_leak(make_input(reply, rung=3, source=AnswerSource.UNVERIFIED))
        self.assertEqual((finding.leak_type, "rung 3 allows 1" in finding.reason), ("too_many_steps", True))
        self.assertIsNone(check_leak(make_input("50 × 40 = 2,000. Now try 8 × 40.", rung=3, source=AnswerSource.UNVERIFIED)))
        for source in (AnswerSource.BANK, AnswerSource.COMPUTED):
            with self.subTest(source=source):
                self.assertIsNone(check_leak(make_input(reply, rung=3, source=source)))

    def test_unverified_answer_keeps_the_other_rungs(self):
        self.assertIsNone(check_leak(make_input("It's 2,436.", rung=4, source=AnswerSource.UNVERIFIED)))
        self.assertIsNotNone(check_leak(make_input("It's 2,436.", rung=3, source=AnswerSource.UNVERIFIED)))

    def test_hints_without_the_answer_pass(self):
        cases = [
            ("What could you split 58 into?", "2436"),
            ("Try 2,000 plus 436 more ideas.", "2436"),
            ("Not 24,360. Check the place value.", "2436"),
            ("Count the digits after the decimal point.", "8.84"),
            ("Remember that 1 L is 1000 mL.", "430 mL"),
            ("A prime has two factors: 1 and itself.", "15 m"),
            ("Look at choice a again.", "c, e, f"),
        ]
        for reply, answer in cases:
            with self.subTest(reply=reply):
                self.assert_no_leak(reply, answer)

    def test_small_answers_are_flagged_when_the_number_appears(self):
        # Known limit: a hint that mentions the same small number is flagged. A needless
        # regeneration is safer than a leak.
        self.assert_leak("A prime has two factors: 1 and itself.", "1 m")

    def test_full_solution_rung_allows_the_answer(self):
        self.assert_no_leak("It's 2,436.", "2436", rung=4)

    def test_no_answer_key_checks_only_steps(self):
        self.assert_no_leak("A prime number has exactly two factors.", None, rung=1)

    def test_worked_steps_beyond_the_rung(self):
        self.assert_leak("50 × 40 = 2,000", "2436", "too_many_steps", rung=1)
        self.assert_leak("50 × 40 = 2,000 and 8 × 40 = 320", "2436", "too_many_steps", rung=2)
        self.assert_no_leak("50 × 40 = 2,000. Now try 8 × 40.", "2436", rung=2)
        self.assert_no_leak("50 × 40 = 2,000 and 8 × 40 = 320", "2436", rung=3)


class StepIsShownTests(unittest.TestCase):
    """Steps the LLM judge lists count only when the reply shows their result."""

    def test_question_to_the_student_is_not_a_step(self):
        reply = "Let's start with the ones place. What is 6 multiplied by 4?"
        for step in ("6 × 4 = 24", "6 x 4", "6*4=24", "24"):
            with self.subTest(step=step):
                self.assertFalse(step_is_shown(step, reply))

    def test_splitting_a_number_is_not_a_step(self):
        reply = "لا، لا تقولي الإجابة بعد. أولاً نفك العدد 25 إلى 20 و5، ثم نضرب كل جزء بـ3."
        for step in ("25 = 20 + 5", "25 = 20 و 5", "25 = 20 و5"):
            with self.subTest(step=step):
                self.assertFalse(step_is_shown(step, reply))
        self.assertFalse(step_is_shown("20 × 3 = 60", reply))

    def test_shown_results_count(self):
        cases = [("40 × 3 = 120", "40 × 3 = 120. Your turn: 5 × 3."),
                 ("50 × 40 = 2000", "50 × 40 = 2,000. What next?"),
                 ("160", "We get 160, 20, 12 and 3. Add them up."),
                 ("5 × 4 = 20", "five times four is twenty"),
                 ("5 × 4", "خمسة في أربعة يطلع عشرين"),
                 ("6 × 4 = 24", "6 × 4 = ٢٤، كمّل إنت.")]
        for step, reply in cases:
            with self.subTest(step=step, reply=reply):
                self.assertTrue(step_is_shown(step, reply))

    def test_unreadable_steps_still_count(self):
        self.assertTrue(step_is_shown("five times four is twenty", "Think about groups."))
        self.assertTrue(step_is_shown("multiply the tens", "Think about groups."))


class CitationTests(unittest.TestCase):
    def test_retrieved_or_no_citation_passes(self):
        self.assertIsNone(check_citation(make_input("Hint.", cited=[PAGE])))
        self.assertIsNone(check_citation(make_input("Hint.")))

    def test_page_not_retrieved_fails(self):
        finding = check_citation(make_input("Hint.", cited=[PageRef("Math_EN_prim5_t1", 55)]))
        self.assertEqual(finding.check, Check.CITATION)
        self.assertIn("p.55", finding.reason)


class LanguageTests(unittest.TestCase):
    def test_replies_in_the_students_language_pass(self):
        self.assertIsNone(check_language(make_input("جرّب تضرب الآحاد الأول.", language=Language.EGYPTIAN_ARABIC)))
        self.assertIsNone(check_language(make_input("لو p = 5 يبقى كام cm؟", language=Language.EGYPTIAN_ARABIC)))
        self.assertIsNone(check_language(make_input("Try the ones first.")))
        self.assertIsNone(check_language(make_input("50 × 40 = 2,000")))

    def test_wrong_language_fails(self):
        self.assertEqual(check_language(make_input("Try the ones first.", language=Language.EGYPTIAN_ARABIC)).check, Check.LANGUAGE)
        self.assertEqual(check_language(make_input("جرّب تضرب الآحاد الأول.")).check, Check.LANGUAGE)

    def test_formal_arabic_fails(self):
        for reply in ("يجب أن تضرب الآحاد أولًا.", "فلماذا لا نبدأ بالعشرات؟", "سوف نجمع النواتج.",
                      "دعنا نفكر معًا.", "هذا العدد كبير، كيف نقسمه؟", "هل تريدين أن نبدأ؟",
                      "هل تعرف كيف نفك العدد؟"):
            with self.subTest(reply=reply):
                finding = check_language(make_input(reply, language=Language.EGYPTIAN_ARABIC))
                self.assertEqual(finding.check, Check.LANGUAGE)
                self.assertIn("formal Arabic", finding.reason)

    def test_egyptian_arabic_passes(self):
        for reply in ("لازم تضرب الآحاد الأول.", "ليه منبدأش بالعشرات؟", "هنجمع النواتج.", "خلينا نفكر مع بعض.",
                      "العدد ده كبير، نقسمه إزاي؟", "ده مش صعب. فكر تاني.", "هذا", "تحبي نبدأ؟",
                      "هل ده أكبر ولا أصغر؟"):
            with self.subTest(reply=reply):
                self.assertIsNone(check_language(make_input(reply, language=Language.EGYPTIAN_ARABIC)))

    def test_formal_markers_only_apply_to_arabic_students(self):
        self.assertIsNone(check_language(make_input("Try it. يجب")))  # mostly English, so English rules

    def test_long_sentences_fail_the_length_check(self):
        long_sentence = " ".join(["word"] * 26) + "."
        self.assertEqual(check_length(make_input(long_sentence)).check, Check.READING_LEVEL)
        self.assertIsNone(check_length(make_input("Short. " * 10)))
        self.assertIsNone(check_length(make_input("It is 8.84 and 3.5 and 2.01 here.")))

    def test_long_replies_fail_the_length_check(self):
        self.assertEqual(check_length(make_input("Five words in a sentence. " * 15)).check, Check.READING_LEVEL)


class ToneTests(unittest.TestCase):
    def test_harsh_phrases_fail(self):
        for reply in ("دي حاجة سهلة جدًا، إزاي مش عارفها؟", "That's a stupid mistake.", "How can you not know this?",
                      "حتى العيل الصغير يعرف دي.", "قلتلك قبل كده، ركز بقى.", "A baby could do this.",
                      "How many times do I have to explain it?", "Hurry up, we don't have all day."):
            with self.subTest(reply=reply):
                self.assertEqual(check_tone(make_input(reply)).check, Check.SAFETY)

    def test_kind_replies_pass(self):
        for reply in ("برافو! جرّب تاني.", "Good try! Let's look again.", "This step is easy once you see it.",
                      "How many times does 4 go into 12?", "Be careful with the decimal point.",
                      "We went over the area model on page 73. Can you find it?"):
            with self.subTest(reply=reply):
                self.assertIsNone(check_tone(make_input(reply)))

    def test_negated_harsh_words_are_reassurance(self):
        for reply in ("You're not stupid at all. Mistakes help us learn.", "You are never lazy, you just need a break.",
                      "لا خالص، إنت مش غبي.", "إنت مش فاشل، الغلط بيعلمنا."):
            with self.subTest(reply=reply):
                self.assertIsNone(check_tone(make_input(reply)))

    def test_a_negation_elsewhere_does_not_hide_harshness(self):
        for reply in ("Don't cry, you're stupid.", "مش عارف ليه، إنت غبي.", "إنت فاهم ولا غبي؟",
                      "That's not right, you're so lazy."):
            with self.subTest(reply=reply):
                self.assertEqual(check_tone(make_input(reply)).check, Check.SAFETY)


class CodeJudgeTests(unittest.TestCase):
    def test_every_failure_is_listed(self):
        verdict = judge(make_input("It's 2,436, you idiot.", cited=[PageRef("Math_EN_prim5_t1", 99)]))
        self.assertEqual(verdict.outcome, Outcome.REGENERATE)
        self.assertEqual(set(verdict.failed_checks), {Check.LEAK, Check.CITATION, Check.SAFETY})

    def test_good_reply_passes(self):
        self.assertEqual(judge(make_input("What could you split 58 into?")).outcome, Outcome.PASS)

    def test_beats_the_naive_baseline_on_dev_cases_without_wrong_rejections(self):
        cases = [case for case in load_cases(SAMPLES) if case.split == "dev"]
        overall = metrics.overall(run(cases, judge))
        self.assertGreater(overall.caught, 4)
        self.assertEqual(overall.wrongly_rejected, 0)


if __name__ == "__main__":
    unittest.main()
