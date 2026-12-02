import json
import unittest

from eduagent_kg.evaluation.retrieval import DEFAULT_QUESTIONS, evaluate_retrieval, render_report

from test_queries import _graph


def _question(text, accepted, learn_first=(), category="names_topic"):
    return {"question": text, "category": category, "accepted": accepted,
            "learn_first": [list(group) for group in learn_first]}


class RetrievalEvaluationTest(unittest.TestCase):
    def test_search_scores_come_from_the_rank_of_the_first_accepted_node(self):
        report = evaluate_retrieval(_graph(set()), [
            _question("subtraction", ["Subtraction"]),                      # rank 1
            _question("subtraction", ["Vertical subtraction"]),             # lower rank
            _question("52 - 27", ["Subtraction"], category="numbers_only"),  # finds nothing
        ])
        first, second, third = report["questions"]
        self.assertEqual(first["rank"], 1)
        self.assertGreater(second["rank"], 1)
        self.assertIsNone(third["rank"])
        metrics = report["search"]["all_on_topic"]
        self.assertEqual(metrics["hit_at_1"], round(1 / 3, 3))
        self.assertEqual(metrics["mrr"], round((1 + 1 / second["rank"]) / 3, 3))
        self.assertEqual(metrics["nothing_found"], 1)
        self.assertEqual(report["search"]["numbers_only"]["hit_at_5"], 0)

    def test_precision_counts_only_the_nodes_that_were_returned(self):
        report = evaluate_retrieval(_graph(set()), [_question("addition", ["Addition"])])
        self.assertEqual(report["questions"][0]["found"], ["Addition"])
        self.assertEqual(report["search"]["all_on_topic"]["precision_at_3"], 1.0)

    def test_off_topic_questions_are_scored_apart_from_search(self):
        report = evaluate_retrieval(_graph(set()), [
            _question("photosynthesis", [], category="off_topic"),
            _question("subtraction of fractions", [], category="off_topic"),
        ])
        self.assertEqual(report["off_topic"], {"questions": 2, "correctly_empty": 1})
        self.assertEqual(report["search"]["all_on_topic"]["questions"], 0)

    def test_links_are_scored_with_and_without_unreviewed_ones(self):
        # Only Subtraction -> Vertical subtraction is approved.
        report = evaluate_retrieval(_graph({"r2"}), [
            _question("vertical subtraction", ["Vertical subtraction"],
                      [["Subtraction", "Difference"], ["Addition"]]),
        ])
        approved, preview = (
            report["learn_first"][mode] for mode in ("approved_only", "with_unreviewed")
        )
        self.assertEqual(approved["from_best_node"]["recall"], 0.5)
        self.assertEqual(preview["from_best_node"]["recall"], 1.0)
        self.assertEqual(preview["from_question"]["recall"], 1.0)

    def test_a_bad_search_lowers_only_the_from_question_score(self):
        report = evaluate_retrieval(_graph(set()), [
            _question("52 - 27", ["Vertical subtraction"], [["Subtraction"]]),
        ])
        links = report["learn_first"]["with_unreviewed"]
        self.assertEqual(links["from_best_node"]["recall"], 1.0)
        self.assertEqual(links["from_question"]["recall"], 0.0)
        self.assertEqual(links["from_question"]["no_prerequisites"], 1)

    def test_unknown_names_are_rejected(self):
        for question in (_question("x", ["Renamed"]), _question("x", ["Addition"], [["Renamed"]])):
            with self.assertRaisesRegex(ValueError, "Renamed"):
                evaluate_retrieval(_graph(set()), [question])

    def test_report_lists_misses(self):
        report = evaluate_retrieval(_graph(set()), [_question("52 - 27", ["Subtraction"])])
        self.assertIn("52 - 27", render_report(report))

    def test_saved_questions_are_well_formed(self):
        questions = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))
        self.assertEqual(len({q["question"] for q in questions}), len(questions))
        for question in questions:
            self.assertEqual(not question["accepted"], question["category"] == "off_topic")


if __name__ == "__main__":
    unittest.main()
