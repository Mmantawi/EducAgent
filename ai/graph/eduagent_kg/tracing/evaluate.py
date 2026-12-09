"""Cold-start check: how well does the tracer predict new students' answers, with and without a graph?

Every student starts from nothing. Before each answer the tracer predicts the chance it is right,
then sees the answer. Scores (AUC, log loss) are reported for:

- the first k answers of each student (k in CUTOFFS): the very start of a new student;
- "new skill": a student's first answer on each skill. Without a graph every such prediction
  is the same prior, so this is where prerequisite links can help most.

Settings are the same defaults for every graph, so the only difference is the graph.
"""

import math
import random
from dataclasses import dataclass

from .bkt import BKTParams, predict_correct
from .state import PrerequisiteGraph, StudentState

CUTOFFS = (5, 10, 20, 50)


@dataclass(frozen=True)
class Response:
    skill_id: str
    correct: bool


@dataclass(frozen=True)
class Prediction:
    index: int        # position in the student's sequence, from 0
    new_skill: bool   # the student's first answer on this skill
    chance: float
    correct: bool


def predict(students: dict[str, list[Response]], graph: PrerequisiteGraph | None, params: BKTParams,
            max_answers: int | None = None) -> list[Prediction]:
    out = []
    for responses in students.values():
        state, seen = StudentState(graph, params.prior), set()
        for index, response in enumerate(responses[:max_answers]):
            out.append(Prediction(index, response.skill_id not in seen,
                                  predict_correct(state.get(response.skill_id), params), response.correct))
            seen.add(response.skill_id)
            state.observe([response.skill_id], response.correct, params)
    return out


def auc(predictions: list[Prediction]) -> float | None:
    """Chance a random right answer got a higher prediction than a random wrong one (ties count half)."""
    ranked = sorted(predictions, key=lambda p: p.chance)
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j].chance == ranked[i].chance:
            j += 1
        rank_sum += sum(1 for p in ranked[i:j] if p.correct) * (i + j + 1) / 2
        i = j
    right = sum(p.correct for p in predictions)
    wrong = len(predictions) - right
    if not right or not wrong:
        return None
    return (rank_sum - right * (right + 1) / 2) / (right * wrong)


def log_loss(predictions: list[Prediction]) -> float | None:
    if not predictions:
        return None
    eps = 1e-6
    return -sum(math.log(max(eps, p.chance if p.correct else 1 - p.chance)) for p in predictions) / len(predictions)


def score(predictions: list[Prediction]) -> dict:
    groups = {f"first {k}": [p for p in predictions if p.index < k] for k in CUTOFFS}
    groups["new skill"] = [p for p in predictions if p.new_skill]
    groups["all"] = predictions
    return {name: {"n": len(group), "auc": _round(auc(group)), "log_loss": _round(log_loss(group))}
            for name, group in groups.items()}


def compare(students: dict[str, list[Response]], graphs: dict[str, PrerequisiteGraph | None],
            params: BKTParams | None = None, max_answers: int | None = None) -> dict[str, dict]:
    params = params or BKTParams()
    return {name: score(predict(students, graph, params, max_answers)) for name, graph in graphs.items()}


def shuffled(prerequisites: dict[str, set[str]], seed: int = 0) -> dict[str, set[str]]:
    """The same number of links between random skills: checks that a gain comes from the right links."""
    skills = sorted({s for skill, before in prerequisites.items() for s in (skill, *before)})
    count = sum(len(before) for before in prerequisites.values())
    rng, links = random.Random(seed), set()
    while len(links) < min(count, len(skills) * (len(skills) - 1)):
        a, b = rng.sample(skills, 2)
        links.add((a, b))
    out: dict[str, set[str]] = {}
    for before, skill in links:
        out.setdefault(skill, set()).add(before)
    return out


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
