"""Mastery per student and skill, from the question bank and the graph's prerequisites."""

import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from eduagent_kg.question_bank.assemble import is_kt_ready
from eduagent_kg.question_bank.checks import normalize_text, parse_number
from eduagent_kg.question_bank.schemas import AnswerType, Question

from .attempts import Attempt, AttemptLog
from .bkt import DEFAULT_LEARN, DEFAULT_PRIOR, DEFAULT_SLIP, MASTERED, MAX_GUESS, BKTParams, update

GUESS_TYPED_NUMBER = 0.05  # guessing "234,000" outright is unlikely
GUESS_SHORT_TEXT = 0.10
COMPARISON_SIGNS = {"<", ">", "="}
MAX_SHORT_ANSWER_WORDS = 3  # longer short_text answers are phrased too freely to mark by code
WEAK_PREREQUISITE = 0.5
PREREQUISITE_PRIOR_FLOOR = 0.10  # prior when a prerequisite is known to be unmastered


class Course:
    """The KT-ready questions of one book and its skill prerequisites."""

    def __init__(self, questions: list[Question], prerequisites: dict[str, set[str]] | None = None) -> None:
        self.questions = {q.question_id: q for q in questions if is_kt_ready(q) and auto_gradable(q)}
        self.by_skill: dict[str, list[Question]] = defaultdict(list)
        self.skill_names: dict[str, str] = {}
        for question in self.questions.values():
            for skill in question.skills:
                self.by_skill[skill.canonical_id].append(question)
                self.skill_names[skill.canonical_id] = skill.name
        # Teaching order: the bank lists lessons and questions in book order.
        self.skill_order = list(self.by_skill)
        self.prerequisites = {skill: set(before) & set(self.by_skill)
                              for skill, before in (prerequisites or {}).items()}

    @classmethod
    def load(cls, bank_path: Path, graph_path: Path | None = None) -> "Course":
        questions = [Question.model_validate(json.loads(line))
                     for line in Path(bank_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(questions, load_prerequisites(graph_path) if graph_path else None)


def load_prerequisites(graph_path: Path) -> dict[str, set[str]]:
    """skill -> skills that come before it. Only accepted edges, not the review candidates."""
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    before: dict[str, set[str]] = defaultdict(set)
    for edge in graph.get("relationships", []):
        if edge.get("relationship_type") == "PREREQUISITE_FOR":
            before[edge["target_canonical_id"]].add(edge["source_canonical_id"])
    return dict(before)


def auto_gradable(question: Question) -> bool:
    if question.answer_type == AnswerType.SHORT_TEXT:
        return len(question.answer.split()) <= MAX_SHORT_ANSWER_WORDS
    return question.answer_type in (AnswerType.NUMBER, AnswerType.MULTIPLE_CHOICE)


def params_for(question: Question, prior: float = DEFAULT_PRIOR) -> BKTParams:
    """Guess depends on how the question is answered; the rest are defaults."""
    if question.answer_type == AnswerType.MULTIPLE_CHOICE and question.choices:
        guess = 1 / len(question.choices)
    elif question.answer.strip() in COMPARISON_SIGNS:
        guess = 1 / len(COMPARISON_SIGNS)
    elif question.answer_type == AnswerType.NUMBER:
        guess = GUESS_TYPED_NUMBER
    else:
        guess = GUESS_SHORT_TEXT
    return BKTParams(prior=prior, learn=DEFAULT_LEARN, guess=min(guess, MAX_GUESS), slip=DEFAULT_SLIP)


def grade(question: Question, given: str) -> bool:
    """Is the student's answer the bank's answer? Numbers compare by value, text after normalizing."""
    expected, given = question.answer.strip(), given.strip()
    if not given:
        return False
    if question.answer_type in (AnswerType.NUMBER, AnswerType.MULTIPLE_CHOICE):
        want, got = parse_number(expected), parse_number(given)
        if want is not None and got is not None:
            return Fraction(want) == Fraction(got)
    return _plain(expected) == _plain(given)


def _plain(text: str) -> str:
    return re.sub(r"[.\s]+$", "", normalize_text(text))


class KnowledgeTracer:
    """Mastery of every skill for every student. Replay the attempt log to rebuild it."""

    def __init__(self, course: Course, log: AttemptLog | None = None) -> None:
        self.course = course
        self.log = log
        self.mastery: dict[str, dict[str, float]] = defaultdict(dict)
        self.answered: dict[str, set[str]] = defaultdict(set)
        if log:
            for attempt in log.read():
                self._apply(attempt)

    def prior(self, student_id: str, skill_id: str) -> float:
        """Default prior, lowered when the student is weak on a prerequisite already traced."""
        known = [self.mastery[student_id][p] for p in self.course.prerequisites.get(skill_id, ())
                 if p in self.mastery[student_id]]
        if known and min(known) < WEAK_PREREQUISITE:
            return PREREQUISITE_PRIOR_FLOOR
        return DEFAULT_PRIOR

    def get(self, student_id: str, skill_id: str) -> float:
        return self.mastery[student_id].get(skill_id, self.prior(student_id, skill_id))

    def answer(self, student_id: str, question_id: str, given: str) -> Attempt:
        """Grade an answer, update every skill the question is tagged with, and log it."""
        question = self.course.questions[question_id]
        attempt = Attempt(student_id=student_id, question_id=question_id, answer=given,
                          correct=grade(question, given), skill_ids=[s.canonical_id for s in question.skills])
        self._apply(attempt)
        if self.log:
            self.log.append(attempt)
        return attempt

    def _apply(self, attempt: Attempt) -> None:
        question = self.course.questions.get(attempt.question_id)
        if question is None:  # removed from the bank since: keep the log line, skip it here
            return
        for skill_id in attempt.skill_ids:
            current = self.get(attempt.student_id, skill_id)
            self.mastery[attempt.student_id][skill_id] = update(current, attempt.correct, params_for(question))
        self.answered[attempt.student_id].add(attempt.question_id)

    def mastered(self, student_id: str, skill_id: str) -> bool:
        return self.get(student_id, skill_id) >= MASTERED

    def next_skill(self, student_id: str) -> str | None:
        """The first unmastered skill in teaching order; a weak prerequisite of it comes first."""
        for skill_id in self.course.skill_order:
            if self.mastered(student_id, skill_id) or not self._unanswered(student_id, skill_id):
                continue
            for before in self.course.prerequisites.get(skill_id, ()):
                if (before in self.mastery[student_id] and self.get(student_id, before) < WEAK_PREREQUISITE
                        and self._unanswered(student_id, before)):
                    return before
            return skill_id
        return None

    def next_question(self, student_id: str, skill_id: str | None = None) -> Question | None:
        skill_id = skill_id or self.next_skill(student_id)
        if skill_id is None:
            return None
        left = self._unanswered(student_id, skill_id)
        return left[0] if left else None

    def _unanswered(self, student_id: str, skill_id: str) -> list[Question]:
        done = self.answered[student_id]
        return [q for q in self.course.by_skill.get(skill_id, []) if q.question_id not in done]

    def report(self, student_id: str) -> list[dict]:
        """Every traced skill in teaching order, with its mastery."""
        return [{"skill_id": s, "skill": self.course.skill_names[s], "mastery": round(self.get(student_id, s), 3),
                 "mastered": self.mastered(student_id, s)}
                for s in self.course.skill_order if s in self.mastery[student_id]]
