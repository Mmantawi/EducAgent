import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from eduagent_kg.tracing import junyi
from eduagent_kg.tracing.junyi_extract import build_prompt, exercise_list, extract

EXERCISES = [
    {"name": "addition_1", "prerequisites": "", "topic": "addition", "area": "arithmetic"},
    {"name": "addition_2", "prerequisites": "addition_1", "topic": "addition", "area": "arithmetic"},
    {"name": "multiplication_1", "prerequisites": "addition_2,unknown_ex", "topic": "multiplication",
     "area": "arithmetic"},
]


def write_data(folder: Path) -> None:
    fields = ["name", "live", "prerequisites", "h_position", "v_position", "creation_date",
              "seconds_per_fast_problem", "pretty_display_name", "short_display_name", "topic", "area"]
    with (folder / junyi.EXERCISES).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for e in EXERCISES:
            writer.writerow({**{f: "" for f in fields}, **e})
    log = [("1", "addition_1", 30, "true"), ("1", "addition_2", 10, "false"), ("1", "addition_1", 20, "true"),
           ("1", "multiplication_1", 40, "false"), ("1", "addition_2", 50, "true"),
           ("2", "addition_1", 5, "true")]  # student 2 has too few answers
    with gzip.open(folder / junyi.LOG, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "exercise", "time_done", "correct"])
        writer.writerows(log)


class FakeJudge:
    model_name = "fake"

    def __init__(self, answers: dict[str, list[dict]]):
        self.answers = answers
        self.prompts = []

    def complete(self, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        topic = prompt.split('the topic "')[1].split('"')[0]
        return json.dumps({"prerequisites": self.answers.get(topic, [])})


class JunyiTests(unittest.TestCase):
    def test_expert_links_skip_unknown_names(self):
        self.assertEqual(junyi.expert_prerequisites(EXERCISES),
                         {"addition_2": {"addition_1"}, "multiplication_1": {"addition_2"}})

    def test_sample_sequences_sorted_and_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_data(folder)
            students = junyi.sample_sequences(folder, fraction=1.0)
            self.assertEqual(list(students), ["1"])
            self.assertEqual([r.skill_id for r in students["1"]],
                             ["addition_2", "addition_1", "addition_1", "multiplication_1", "addition_2"])
            self.assertTrue((folder / junyi.SEQUENCES).is_file())
            (folder / junyi.LOG).unlink()  # the second run reads the cache
            self.assertEqual(junyi.sample_sequences(folder, fraction=1.0), students)

    def test_main_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_data(folder)
            extracted = folder / "extracted.json"
            extracted.write_text(json.dumps({"addition_2": ["addition_1", "nope"]}), encoding="utf-8")
            self.assertEqual(junyi.main(["--data", str(folder), "--fraction", "1",
                                         "--graph", f"extracted={extracted}"]), 0)
            results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(set(results["results"]), {"no map", "expert map", "shuffled expert map", "extracted"})


    def test_map_agreement(self):
        expert = {"b": {"a"}, "c": {"b"}}
        ratings = {frozenset(("a", "b")): 8.0, frozenset(("a", "c")): 6.0, frozenset(("b", "d")): 2.0}
        result = junyi.map_agreement({"b": {"a"}, "c": {"a"}, "d": {"c"}}, expert, ratings)
        self.assertEqual(result["same as expert"], 1)
        self.assertEqual(result["within 2 expert links"], 2)   # a -> c skips one step
        self.assertEqual(result["mean rating, linked"], 7.0)
        self.assertEqual(result["mean rating, not linked"], 2.0)


class ExtractTests(unittest.TestCase):
    def test_prompt_never_shows_the_expert_map(self):
        listing = exercise_list(EXERCISES)
        prompt = build_prompt(listing, "addition", ["addition_1", "addition_2"])
        self.assertIn("[arithmetic / multiplication] multiplication_1", prompt)
        self.assertNotIn("unknown_ex", prompt)

    def test_rules(self):
        judge = FakeJudge({
            "addition": [
                {"exercise": "addition_2", "prerequisite": "addition_1", "strength": 9},
                {"exercise": "addition_1", "prerequisite": "addition_2", "strength": 8},   # loop
                {"exercise": "addition_2", "prerequisite": "made_up", "strength": 10},     # not listed
            ],
            "multiplication": [
                {"exercise": "multiplication_1", "prerequisite": "addition_2", "strength": 10},
                {"exercise": "multiplication_1", "prerequisite": "addition_1", "strength": 5},  # weak
                {"exercise": "addition_1", "prerequisite": "multiplication_1", "strength": 9},  # other topic
            ],
        })
        exercises = [{k: e[k] for k in ("name", "topic", "area")} for e in EXERCISES]
        links, report = extract(exercises, judge, concurrency=1)
        self.assertEqual(links, {"addition_2": ["addition_1"], "multiplication_1": ["addition_2"]})
        self.assertEqual(report["accepted"], 2)
        self.assertEqual(sum(report["skipped"].values()), 4)
        self.assertEqual(len(judge.prompts), 2)


if __name__ == "__main__":
    unittest.main()
