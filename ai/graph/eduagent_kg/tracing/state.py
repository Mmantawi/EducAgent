"""One student's mastery of every skill, with evidence shared along prerequisite links.

Plain BKT updates only the skill a question practises. With a prerequisite graph, one answer also
says something about nearby skills, before the student has seen any question on them:

- a right answer on a skill: its prerequisites are probably known (strong), and the skills that
  build on it are a little more likely (weak);
- a wrong answer: the skills that build on it are probably not known (strong), and its
  prerequisites are a little less likely (weak).

Those skills get a weakened Bayes update (no learning step: they weren't practised). The weight
halves with each extra link, up to MAX_HOPS links away.
"""

from collections import defaultdict

from .bkt import DEFAULT_PRIOR, BKTParams, posterior, update

STRONG = 0.5
WEAK = 0.15
HOP_DECAY = 0.5
MAX_HOPS = 2


class PrerequisiteGraph:
    def __init__(self, prerequisites: dict[str, set[str]]) -> None:
        """``prerequisites``: skill -> the skills that come before it."""
        self.before = {skill: set(before) for skill, before in prerequisites.items()}
        self.after: dict[str, set[str]] = defaultdict(set)
        for skill, before in self.before.items():
            for earlier in before:
                self.after[earlier].add(skill)

    def neighbours(self, skill: str, correct: bool) -> dict[str, float]:
        """Skills within MAX_HOPS links and how much weight this answer carries for each."""
        weights: dict[str, float] = {}
        for links, first in ((self.before, STRONG if correct else WEAK), (self.after, WEAK if correct else STRONG)):
            frontier, weight = {skill}, first
            for _ in range(MAX_HOPS):
                frontier = {n for s in frontier for n in links.get(s, ())} - {skill}
                for other in frontier:
                    weights[other] = max(weights.get(other, 0.0), weight)
                weight *= HOP_DECAY
        return weights


class StudentState:
    def __init__(self, graph: PrerequisiteGraph | None = None, prior: float = DEFAULT_PRIOR) -> None:
        self.graph = graph
        self.prior = prior
        self.mastery: dict[str, float] = {}

    def get(self, skill: str) -> float:
        return self.mastery.get(skill, self.prior)

    def observe(self, skills: list[str], correct: bool, params: BKTParams) -> None:
        """Update the practised skills, then share the evidence with their neighbours."""
        shared: dict[str, float] = {}
        if self.graph:
            for skill in skills:
                for other, weight in self.graph.neighbours(skill, correct).items():
                    if other not in skills:
                        shared[other] = max(shared.get(other, 0.0), weight)
        for skill in skills:
            self.mastery[skill] = update(self.get(skill), correct, params)
        for other, weight in shared.items():
            current = self.get(other)
            self.mastery[other] = current + weight * (posterior(current, correct, params) - current)
