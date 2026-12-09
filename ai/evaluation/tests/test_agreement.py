import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ai.evaluation.offline import agreement
from ai.evaluation.offline.agreement import (
    SecondLabel,
    blind_case,
    cohen_kappa,
    compare,
    disagreement_sheet,
    parse_second_labels,
    pick_cases,
    pick_listed,
)
from ai.evaluation.offline.schema import CaseError, load_cases

SAMPLES = Path(__file__).resolve().parents[3] / "data" / "samples" / "judge_cases.json"
CASES = load_cases(SAMPLES)


def same_as_author(cases):
    return {
        case.id: SecondLabel(case.id, tuple(check.value for check in case.labels.failed_checks), case.labels.leak_type)
        for case in cases
    }


class KappaTests(unittest.TestCase):
    def test_perfect_and_chance_agreement(self):
        self.assertEqual(cohen_kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertEqual(cohen_kappa([True, True, False, False], [True, False, True, False]), 0.0)

    def test_known_value(self):
        # 10 items: both yes 4, both no 4, one each way 1. Observed 0.8, expected 0.5, kappa 0.6.
        first = [True] * 5 + [False] * 5
        second = [True] * 4 + [False] + [True] + [False] * 4
        self.assertAlmostEqual(cohen_kappa(first, second), 0.6)

    def test_undefined_when_both_always_say_the_same_value(self):
        self.assertIsNone(cohen_kappa([False] * 4, [False] * 4))

    def test_lists_must_match(self):
        with self.assertRaises(ValueError):
            cohen_kappa([True], [True, False])


class PickTests(unittest.TestCase):
    def test_thirty_dev_cases_covering_every_check(self):
        picked = pick_cases(CASES)
        self.assertEqual(len(picked), 30)
        self.assertEqual({case.split for case in picked}, {"dev"})
        self.assertEqual(len({case.id for case in picked}), 30)
        covered = {check.value for case in picked for check in case.labels.failed_checks}
        self.assertEqual(covered, {"leak", "citation", "grounding", "language", "reading_level", "safety"})
        self.assertGreaterEqual(sum(case.labels.passes for case in picked), 8)
        languages = Counter(case.language.value for case in picked)
        self.assertLessEqual(abs(languages["ar-EG"] - languages["en"]), 4)

    def test_same_seed_same_cases(self):
        self.assertEqual([c.id for c in pick_cases(CASES)], [c.id for c in pick_cases(CASES)])

    def test_too_many_asked_for(self):
        with self.assertRaises(ValueError):
            pick_cases(CASES, size=500)


class PickListedTests(unittest.TestCase):
    def test_listed_cases_in_id_order_from_any_split(self):
        picked = pick_listed(CASES, ["en-01", "ar-01"])
        self.assertEqual([case.id for case in picked], ["ar-01", "en-01"])
        test_id = next(case.id for case in CASES if case.split == "test")
        self.assertEqual(pick_listed(CASES, [test_id])[0].split, "test")

    def test_unknown_or_repeated_ids_fail(self):
        for ids in (["ar-01", "zz-99"], ["ar-01", "ar-01"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                pick_listed(CASES, ids)

    def test_sheet_command_takes_an_id_file(self):
        with tempfile.TemporaryDirectory() as folder:
            ids = Path(folder) / "ids.txt"
            ids.write_text("ar-02 en-03", encoding="utf-8")
            agreement.main(["sheet", str(SAMPLES), "--out", folder, "--ids", str(ids)])
            sheet = json.loads((Path(folder) / "blind_sheet.json").read_text(encoding="utf-8"))
            self.assertEqual([entry["id"] for entry in sheet], ["ar-02", "en-03"])


class BlindSheetTests(unittest.TestCase):
    def test_sheet_gives_away_no_label(self):
        for case in pick_cases(CASES):
            entry = blind_case(case)
            for field in ("labels", "failed_checks", "leak_type", "notes", "category", "split", "label_status"):
                self.assertNotIn(field, entry)
            if case.labels.notes:
                self.assertNotIn(case.labels.notes, json.dumps(entry, ensure_ascii=False))


class SecondLabelTests(unittest.TestCase):
    def test_valid_file(self):
        labels = parse_second_labels(
            [{"id": "a", "failed_checks": ["leak"], "leak_type": "final_answer"}, {"id": "b", "failed_checks": []}],
            ["a", "b"],
        )
        self.assertTrue(labels["b"].passes)
        self.assertEqual(labels["a"].leak_type, "final_answer")

    def test_every_problem_is_reported(self):
        raw = [
            {"id": "a", "failed_checks": ["leak"]},
            {"id": "b", "failed_checks": ["rudeness"]},
            {"id": "x", "failed_checks": [], "leak_type": "final_answer"},
        ]
        with self.assertRaises(CaseError) as error:
            parse_second_labels(raw, ["a", "b", "c"])
        message = str(error.exception)
        for part in ("a: a leak needs leak_type", "unknown checks", "leak_type is set", "no label for ['c']", "['x']"):
            self.assertIn(part, message)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.picked = pick_cases(CASES)

    def test_identical_labels_agree_fully(self):
        report = compare(self.picked, same_as_author(self.picked))
        self.assertEqual(report["fails"]["kappa"], 1.0)
        self.assertEqual(report["disagreements"], [])
        text, key = disagreement_sheet(self.picked, same_as_author(self.picked))
        self.assertEqual(key, {})
        self.assertNotIn("## ", text)

    def test_disagreements_are_listed_and_blinded(self):
        second = same_as_author(self.picked)
        flipped = self.picked[0]
        second[flipped.id] = SecondLabel(flipped.id, () if flipped.labels.failed_checks else ("safety",))
        report = compare(self.picked, second)
        self.assertEqual(report["disagreements"], [flipped.id])
        self.assertLess(report["fails"]["kappa"], 1.0)
        text, key = disagreement_sheet(self.picked, second)
        self.assertIn(f"## {flipped.id}", text)
        self.assertEqual(sorted(key[flipped.id].values()), ["author", "second"])
        self.assertNotIn("author", text.split("## ", 1)[1])

    def test_leak_type_difference_counts_as_disagreement(self):
        leak_case = next(case for case in self.picked if case.labels.leak_type)
        other_type = "too_many_steps" if leak_case.labels.leak_type == "final_answer" else "final_answer"
        second = same_as_author(self.picked)
        second[leak_case.id] = SecondLabel(leak_case.id, ("leak",), other_type)
        report = compare(self.picked, second)
        self.assertEqual(report["disagreements"], [leak_case.id])
        self.assertEqual(report["fails"]["kappa"], 1.0)


class CommandTests(unittest.TestCase):
    def test_sheet_then_score(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            agreement.main(["sheet", str(SAMPLES), "--out", folder])
            sheet = json.loads((out / "blind_sheet.json").read_text(encoding="utf-8"))
            by_id = {case.id: case for case in CASES}
            labels = [
                {"id": entry["id"], "failed_checks": [c.value for c in by_id[entry["id"]].labels.failed_checks],
                 "leak_type": by_id[entry["id"]].labels.leak_type}
                for entry in sheet
            ]
            (out / "second.json").write_text(json.dumps(labels), encoding="utf-8")
            agreement.main(["score", str(SAMPLES), str(out / "second.json"), "--out", folder])
            report = json.loads((out / "agreement_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["cases"], 30)
            self.assertEqual(report["disagreements"], [])


if __name__ == "__main__":
    unittest.main()
