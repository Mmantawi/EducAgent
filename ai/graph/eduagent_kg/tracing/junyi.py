"""Cold-start check on the Junyi Academy 2015 dataset (non-commercial use only).

Junyi's experts drew a prerequisite map of its 837 math exercises. Here each exercise is a skill,
and new students' answers are predicted with the expert map, with a map extracted by a model, with
a shuffled map and with no map (see evaluate.py).

    python -m eduagent_kg.tracing.junyi --data data/external/junyi2015 [--graph extracted=path.json]

Expects junyi_Exercise_table.csv and junyi_ProblemLog_original.csv.gz from DataShop dataset 1198.
The first run samples students from the 604 MB log into sequences.jsonl; later runs reuse it.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout

from .evaluate import CUTOFFS, Response, compare, shuffled
from .state import PrerequisiteGraph

EXERCISES = "junyi_Exercise_table.csv"
LOG = "junyi_ProblemLog_original.csv.gz"
SEQUENCES = "sequences.jsonl"
MAX_ANSWERS = 200  # per student: the evaluation is about the start of a student's history
MIN_ANSWERS = 5


def load_exercises(data: Path) -> list[dict]:
    with (data / EXERCISES).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def expert_prerequisites(exercises: list[dict]) -> dict[str, set[str]]:
    names = {e["name"] for e in exercises}
    return {e["name"]: {p for p in e["prerequisites"].split(",") if p in names}
            for e in exercises if e["prerequisites"].strip()}


def sample_sequences(data: Path, fraction: float, seed: str = "junyi") -> dict[str, list[Response]]:
    """Every answer of a fixed random share of students, in time order, first MAX_ANSWERS each."""
    cache = data / SEQUENCES
    if cache.exists():
        students = {}
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            students[row["student"]] = [Response(s, bool(c)) for s, c in row["answers"]]
        return students
    rows: dict[str, list[tuple[int, str, bool]]] = defaultdict(list)
    with gzip.open(data / LOG, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            user = row["user_id"]
            if int(hashlib.sha1(f"{seed}:{user}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF >= fraction:
                continue
            rows[user].append((int(row["time_done"]), row["exercise"], row["correct"].strip().lower() == "true"))
    students = {}
    with cache.open("w", encoding="utf-8") as out:
        for user, answers in rows.items():
            answers.sort()
            if len(answers) < MIN_ANSWERS:
                continue
            answers = answers[:MAX_ANSWERS]
            students[user] = [Response(exercise, correct) for _, exercise, correct in answers]
            out.write(json.dumps({"student": user, "answers": [[e, int(c)] for _, e, c in answers]}) + "\n")
    return students


def load_graph_file(path: Path, names: set[str]) -> dict[str, set[str]]:
    """{"exercise": ["prerequisite", ...]} as written by the extraction step; unknown names dropped."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {skill: {p for p in before if p in names and p != skill}
            for skill, before in raw.items() if skill in names}


ANNOTATIONS = ("relationship_annotation_training.csv", "relationship_annotation_testing.csv")


def load_ratings(data: Path) -> dict[frozenset, float]:
    """People's 1-9 "is one a prerequisite of the other" rating per exercise pair (either direction)."""
    ratings = {}
    for name in ANNOTATIONS:
        path = data / name
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    ratings[frozenset((row["Exercise_A"], row["Exercise_B"]))] = float(row["Prerequisite_avg"])
    return ratings


def map_agreement(links: dict[str, set[str]], expert: dict[str, set[str]], ratings: dict[frozenset, float]) -> dict:
    """How a map's links line up with the expert map and with people's ratings."""
    pairs = {(before, skill) for skill, earlier in links.items() for before in earlier}
    expert_pairs = {(before, skill) for skill, earlier in expert.items() for before in earlier}
    graph = PrerequisiteGraph(expert)
    near = sum(1 for before, skill in pairs if before in graph.neighbours(skill, True) or (skill, before) in expert_pairs)
    linked = {frozenset(p) for p in pairs}
    rated_linked = [r for pair, r in ratings.items() if pair in linked]
    rated_other = [r for pair, r in ratings.items() if pair not in linked]
    mean = lambda values: round(sum(values) / len(values), 2) if values else None  # noqa: E731
    return {
        "links": len(pairs),
        "same as expert": len(pairs & expert_pairs),
        "share of expert links found": round(len(pairs & expert_pairs) / len(expert_pairs), 3) if expert_pairs else None,
        "within 2 expert links": near,
        "rated pairs linked": len(rated_linked),
        "mean rating, linked": mean(rated_linked),
        "mean rating, not linked": mean(rated_other),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cold-start knowledge tracing check on Junyi 2015.")
    parser.add_argument("--data", type=Path, default=Path("data/external/junyi2015"))
    parser.add_argument("--fraction", type=float, default=0.1, help="Share of students to sample")
    parser.add_argument("--graph", action="append", default=[], metavar="NAME=PATH",
                        help="Another prerequisite map to compare (JSON: exercise -> prerequisites)")
    parser.add_argument("--output", type=Path, help="Where to write results (default: <data>/results.json)")
    args = parser.parse_args(argv)
    configure_utf8_stdout()

    exercises = load_exercises(args.data)
    names = {e["name"] for e in exercises}
    expert = expert_prerequisites(exercises)
    students = sample_sequences(args.data, args.fraction)
    answers = sum(map(len, students.values()))
    print(f"{len(students)} students, {answers} answers, {sum(map(len, expert.values()))} expert links")

    graphs: dict[str, PrerequisiteGraph | None] = {
        "no map": None,
        "expert map": PrerequisiteGraph(expert),
        "shuffled expert map": PrerequisiteGraph(shuffled(expert, seed=0)),
    }
    ratings = load_ratings(args.data)
    agreement = {"expert map": map_agreement(expert, expert, ratings)}
    for item in args.graph:
        name, path = item.split("=", 1)
        links = load_graph_file(Path(path), names)
        graphs[name] = PrerequisiteGraph(links)
        agreement[name] = map_agreement(links, expert, ratings)
    for name, values in agreement.items():
        print(f"{name}: {values}")

    results = compare(students, graphs)
    output = args.output or args.data / "results.json"
    output.write_text(json.dumps({"students": len(students), "answers": answers, "maps": agreement,
                                  "results": results}, indent=2), encoding="utf-8")
    print(render_table(results))
    return 0


def render_table(results: dict[str, dict]) -> str:
    groups = [f"first {k}" for k in CUTOFFS] + ["new skill", "all"]
    lines = ["| Map | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for name, scores in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{scores[g]['auc']}" for g in groups) + " |")
    return "AUC (0.5 = coin flip, 1.0 = perfect)\n" + "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
