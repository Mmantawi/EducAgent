import io
import json
import unittest
from contextlib import redirect_stdout

from ai.evaluation import code_judge, demo_turn
from ai.evaluation.contract import Check, Language, PageRef
from ai.evaluation.demo_turn import (
    SCENARIOS,
    llm_tutor,
    parse_tutor_output,
    scripted_tutor,
    tutor_prompt,
    with_retrieved_pages,
)
from ai.evaluation.turn import Feedback, review_turn

BY_ID = {scenario.id: scenario for scenario in SCENARIOS}


def run(scenario_id):
    scenario = BY_ID[scenario_id]
    return review_turn(scripted_tutor(scenario.scripted_drafts), scenario.context, code_judge.judge)


class FakeProvider:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.answers.pop(0)


class ScenarioTests(unittest.TestCase):
    def test_a_good_hint_passes_first_time(self):
        result = run("pass")
        self.assertFalse(result.used_fallback)
        self.assertEqual(len(result.attempts), 1)

    def test_a_leak_is_redrafted_and_the_redraft_is_sent(self):
        result = run("redraft")
        self.assertFalse(result.used_fallback)
        self.assertEqual(result.attempts[0].verdict.failed_checks, (Check.LEAK,))
        self.assertEqual(result.reply, BY_ID["redraft"].scripted_drafts[1].reply)

    def test_two_failed_drafts_give_the_safe_fallback(self):
        result = run("fallback")
        self.assertTrue(result.used_fallback)
        self.assertIn(Check.CITATION, result.attempts[1].verdict.failed_checks)
        self.assertNotIn("56", result.reply)

    def test_the_command_prints_every_scenario(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(demo_turn.main(["--json"]), 0)
        text = out.getvalue()
        for scenario in SCENARIOS:
            self.assertIn(f"== {scenario.id}:", text)
        records = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
        self.assertEqual([record["used_fallback"] for record in records], [False, False, True])


class LLMTutorTests(unittest.TestCase):
    def test_reads_the_reply_and_citations_from_json_with_extra_text(self):
        draft = parse_tutor_output('Sure!\n{"reply": " Try the ones first. ", "cited_pages": [{"source": "b", "page": "3"}]}')
        self.assertEqual(draft.reply, "Try the ones first.")
        self.assertEqual(draft.cited_pages, (PageRef("b", 3),))

    def test_bad_output_raises_so_the_turn_falls_back(self):
        for text in ("no json here", '{"reply": ""}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_tutor_output(text)
        scenario = BY_ID["pass"]
        result = review_turn(llm_tutor(FakeProvider(["oops"]), scenario.context), scenario.context, code_judge.judge)
        self.assertTrue(result.used_fallback)
        self.assertIn("tutor", result.error)

    def test_the_redraft_prompt_carries_the_judges_instructions(self):
        scenario = BY_ID["redraft"]
        provider = FakeProvider([
            '{"reply": "الإجابة 75.", "cited_pages": []}',
            '{"reply": "فكر في 25 على إنها عشرات وآحاد. تقدر تضرب كل جزء في 3؟", "cited_pages": []}',
        ])
        result = review_turn(llm_tutor(provider, scenario.context), scenario.context, code_judge.judge)
        self.assertFalse(result.used_fallback)
        self.assertNotIn("rejected", provider.prompts[0])
        self.assertIn("do not state or confirm the final answer", provider.prompts[1])

    def test_prompt_names_the_rung_language_and_pages(self):
        context = BY_ID["redraft"].context
        prompt = tutor_prompt(context, Feedback(1, (Check.LEAK,), "r", "Give less help."))
        self.assertIn("rung 1", prompt)
        self.assertIn("Egyptian Arabic", prompt)
        self.assertIn('page="15"', prompt)
        self.assertIn("Give less help.", prompt)

    def test_retrieved_pages_replace_the_scenarios_own(self):
        context = with_retrieved_pages(BY_ID["pass"].context, [{"source": "book", "page": 9, "text": "Multiply the ones."}])
        self.assertEqual([page.ref for page in context.retrieved_pages], [PageRef("book", 9)])
        self.assertEqual(context.language, Language.ENGLISH)


if __name__ == "__main__":
    unittest.main()
