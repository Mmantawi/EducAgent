"""Bayesian Knowledge Tracing for one skill: the update rule and the default settings."""

from dataclasses import dataclass

# Usual BKT ranges (pyBKT starting values, BKT literature). Replace with fitted values once
# real attempts exist.
DEFAULT_PRIOR = 0.25  # a new skill: most students don't know it yet
DEFAULT_LEARN = 0.15  # chance of learning the skill from one practice question
DEFAULT_SLIP = 0.10   # chance of a careless mistake when the skill is known
MAX_GUESS = 0.30      # above this a right answer says too little; BKT can drift to "all luck"
MAX_SLIP = 0.10
MASTERED = 0.95       # mastery line: move on to the next skill


@dataclass(frozen=True)
class BKTParams:
    prior: float = DEFAULT_PRIOR
    learn: float = DEFAULT_LEARN
    guess: float = 0.10
    slip: float = DEFAULT_SLIP

    def __post_init__(self) -> None:
        for name in ("prior", "learn", "guess", "slip"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.guess > MAX_GUESS or self.slip > MAX_SLIP:
            raise ValueError(f"guess must be <= {MAX_GUESS} and slip <= {MAX_SLIP}")


def posterior(mastery: float, correct: bool, params: BKTParams) -> float:
    """Bayes' rule on one answer: the chance the skill was known, given the answer."""
    known = mastery * ((1 - params.slip) if correct else params.slip)
    unknown = (1 - mastery) * (params.guess if correct else (1 - params.guess))
    return known / (known + unknown) if known + unknown else mastery


def update(mastery: float, correct: bool, params: BKTParams) -> float:
    """Mastery after one answer: Bayes' rule on the answer, then the chance of learning from it."""
    after = posterior(mastery, correct, params)
    return after + (1 - after) * params.learn


def predict_correct(mastery: float, params: BKTParams) -> float:
    """Chance the student answers the next question on this skill right."""
    return mastery * (1 - params.slip) + (1 - mastery) * params.guess
