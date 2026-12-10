"""A model guesses Junyi's prerequisite map from exercise names alone, like our pipeline does for books.

The model sees each exercise's name, topic and area, never Junyi's own map. One call per topic:
the whole exercise list is the shared start of every prompt (cached by vLLM), then the topic's
exercises to link. Same rules as the book-level prerequisite pass: direct prerequisites only,
at most 3 per exercise, strength 8+ kept, no loops.

    python -m eduagent_kg.tracing.junyi_extract --exercises exercises.csv --output extracted.json \\
        --base-url http://localhost:8000/v1 --model qwen3-14b

``exercises.csv`` needs only name, topic and area (make_input.py --junyi strips everything else).
"""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.files import write_json_atomic
from eduagent_kg.resolution.book_prerequisites import MAX_PER_TARGET, OpenAICompatibleJudge, parse_answer

PROMPT_VERSION = "junyi-prerequisites-v1"
MIN_STRENGTH = 8

SCHEMA = {
    "type": "object",
    "properties": {"prerequisites": {"type": "array", "items": {
        "type": "object",
        "properties": {"exercise": {"type": "string"}, "prerequisite": {"type": "string"},
                       "strength": {"type": "integer", "minimum": 1, "maximum": 10}},
        "required": ["exercise", "prerequisite", "strength"], "additionalProperties": False}}},
    "required": ["prerequisites"], "additionalProperties": False,
}


def load(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return [{"name": r["name"], "topic": r["topic"], "area": r["area"]} for r in csv.DictReader(handle)]


def exercise_list(exercises: list[dict]) -> str:
    by_place: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in exercises:
        by_place[(e["area"], e["topic"])].append(e["name"])
    return "\n".join(f"[{area} / {topic}] " + ", ".join(sorted(names))
                     for (area, topic), names in sorted(by_place.items()))


def build_prompt(all_exercises: str, topic: str, targets: list[str]) -> str:
    return f"""These are all the exercises of a K-12 math practice website, grouped by area and topic:

{all_exercises}

For each exercise of the topic "{topic}" below, name its DIRECT prerequisites: other exercises
from the list above that a student must already be able to do before this one. Pick from any
topic. A direct prerequisite is the skill this exercise builds on (for example
"adding_fractions" before "adding_fractions_with_unlike_denominators"; "multiplication_1"
before "multiplication_2"), not an exercise that is merely about the same subject.

- At most {MAX_PER_TARGET} per exercise, the most direct first. None if it is a starting point.
- Use exercise names exactly as written in the list.
- strength: 10 = impossible without it, 8 = clearly builds on it, 5 or less = only related.

Exercises to link:
{chr(10).join(targets)}

Return only JSON: {{"prerequisites": [{{"exercise": ..., "prerequisite": ..., "strength": ...}}]}}"""


def extract(exercises: list[dict], judge, cache_dir: Path | None = None, concurrency: int = 4) -> tuple[dict, dict]:
    """(exercise -> prerequisites, report)."""
    names = {e["name"] for e in exercises}
    listing = exercise_list(exercises)
    topics: dict[str, list[str]] = defaultdict(list)
    for e in exercises:
        topics[e["topic"]].append(e["name"])

    def ask(topic: str):
        prompt = build_prompt(listing, topic, sorted(topics[topic]))
        key = hashlib.sha256(f"{PROMPT_VERSION}|{judge.model_name}|{prompt}".encode()).hexdigest()
        cache = cache_dir / f"{re.sub(r'[^A-Za-z0-9_-]', '_', topic)}.json" if cache_dir else None
        if cache and cache.is_file():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("cache_key") == key:
                return topic, parse_answer(saved["raw"]), None
        try:
            raw = judge.complete(prompt, SCHEMA)
            answers = parse_answer(raw)
        except Exception as error:  # one topic failing must not stop the rest
            return topic, [], str(error)[:300]
        if cache:
            write_json_atomic(cache, {"cache_key": key, "topic": topic, "raw": raw})
        return topic, answers, None

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = list(pool.map(ask, sorted(topics)))

    links: dict[str, list[str]] = defaultdict(list)
    adjacency: dict[str, set[str]] = defaultdict(set)  # prerequisite -> exercises after it
    report = {"topics": len(topics), "failed": {}, "accepted": 0, "skipped": defaultdict(int)}
    for topic, answers, error in results:
        if error:
            report["failed"][topic] = error
        for answer in sorted(answers, key=lambda a: -_strength(a)):
            later, earlier = str(answer.get("exercise")), str(answer.get("prerequisite"))
            why = None
            if later not in topics[topic] or earlier not in names or earlier == later:
                why = "name not in the list"
            elif _strength(answer) < MIN_STRENGTH:
                why = f"strength below {MIN_STRENGTH}"
            elif len(links[later]) >= MAX_PER_TARGET or earlier in links[later]:
                why = "too many or repeated"
            elif _reaches(adjacency, later, earlier):
                why = "would create a loop"
            if why:
                report["skipped"][why] += 1
                continue
            links[later].append(earlier)
            adjacency[earlier].add(later)
            report["accepted"] += 1
    report["skipped"] = dict(report["skipped"])
    return {name: before for name, before in links.items() if before}, report


def _strength(answer: dict) -> int:
    try:
        return int(answer.get("strength") or 0)
    except (TypeError, ValueError):
        return 0


def _reaches(adjacency: dict[str, set[str]], start: str, goal: str) -> bool:
    stack, seen = [start], {start}
    while stack:
        current = stack.pop()
        if current == goal:
            return True
        for nxt in adjacency.get(current, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Guess Junyi's prerequisite map from exercise names.")
    parser.add_argument("--exercises", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="qwen3-14b")
    parser.add_argument("--api-key", default="not-needed")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=6000)
    args = parser.parse_args(argv)

    judge = OpenAICompatibleJudge(args.base_url, args.model, args.api_key, max_tokens=args.max_tokens)
    links, report = extract(load(args.exercises), judge, args.output.parent / "junyi_raw", args.concurrency)
    write_json_atomic(args.output, links)
    write_json_atomic(args.output.with_suffix(".report.json"), report)
    print(json.dumps(report, indent=2))
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
