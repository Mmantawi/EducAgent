"""Mastery per student and skill, from the question bank and the graph's prerequisites."""

import json
from collections import defaultdict
from pathlib import Path

from eduagent_kg.question_bank.assemble import auto_gradable, is_kt_ready
from eduagent_kg.question_bank.checks import same_answer
from eduagent_kg.question_bank.review import apply_decisions, read_decisions
from eduagent_kg.question_bank.schemas import AnswerType, Question

from .attempts import Attempt, AttemptLog
from .bkt import DEFAULT_LEARN, DEFAULT_PRIOR, DEFAULT_SLIP, MASTERED, MAX_GUESS, BKTParams
from .state import PrerequisiteGraph, StudentState

GUESS_TYPED_NUMBER = 0.05  # guessing "234,000" outright is unlikely
GUESS_SHORT_TEXT = 0.10
COMPARISON_SIGNS = {"<", ">", "="}
WEAK_PREREQUISITE = 0.5
GENERATED_FILE = "generated-questions.jsonl"
MIN_CANDIDATE_STRENGTH = 8  # the book-level prerequisite pass keeps 8+ (most 7s were topic overlap)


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
                              for skill, before in (prerequisites or {}).items()
                              if skill in self.by_skill and set(before) & set(self.by_skill)}

    @classmethod
    def load(cls, bank_path: Path, graph_path: Path | None = None) -> "Course":
        """The bank, plus generated-questions.jsonl next to it if there is one (variants.py), with
        teachers' decisions applied: rejected questions left out, fixed ones corrected (review.py)."""
        bank_path = Path(bank_path)
        questions = []
        for path in (bank_path, bank_path.parent / GENERATED_FILE):
            if path.is_file():
                questions += [Question.model_validate(json.loads(line))
                              for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        questions = apply_decisions(questions, read_decisions(bank_path.parent))
        return cls(questions, load_prerequisites(graph_path) if graph_path else None)


def load_prerequisites(graph_path: Path, min_strength: int = MIN_CANDIDATE_STRENGTH) -> dict[str, set[str]]:
    """skill -> skills that come before it.

    Uses the links the model found inside a lesson, and the book-wide links it proposed across
    lessons (``candidate_relationships``) with strength ``min_strength`` or more, whether or not
    a person has reviewed them yet: on Junyi Academy such unreviewed model links got most of an
    expert map's gain (docs/research/knowledge-tracing-junyi.md). Rejected links are never used;
    approved ones always are.
    """
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    before: dict[str, set[str]] = defaultdict(set)
    edges = [(edge, False) for edge in graph.get("relationships", [])]
    edges += [(edge, True) for edge in graph.get("candidate_relationships", [])]
    for edge, proposed in edges:
        status = edge.get("review_status")
        if edge.get("relationship_type") != "PREREQUISITE_FOR" or status == "rejected":
            continue
        if proposed and status != "approved" and (edge.get("strength") or 0) < min_strength:
            continue
        before[edge["target_canonical_id"]].add(edge["source_canonical_id"])
    return dict(before)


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
    numeric = question.answer_type in (AnswerType.NUMBER, AnswerType.MULTIPLE_CHOICE)
    return same_answer(question.answer, given, numeric)


class KnowledgeTracer:
    """Mastery of every skill for every student. Replay the attempt log to rebuild it.

    With ``use_prerequisites`` an answer also moves the estimates of linked skills (see state.py).
    """

    def __init__(self, course: Course, log: AttemptLog | None = None, *, use_prerequisites: bool = True) -> None:
        self.course = course
        self.log = log
        self.graph = PrerequisiteGraph(course.prerequisites) if use_prerequisites else None
        self.students: dict[str, StudentState] = {}
        self.answered: dict[str, set[str]] = defaultdict(set)
        if log:
            for attempt in log.read():
                self._apply(attempt)

    def state(self, student_id: str) -> StudentState:
        if student_id not in self.students:
            self.students[student_id] = StudentState(self.graph)
        return self.students[student_id]

    @property
    def mastery(self) -> dict[str, dict[str, float]]:
        return {student: state.mastery for student, state in self.students.items()}

    def get(self, student_id: str, skill_id: str) -> float:
        return self.state(student_id).get(skill_id)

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
        self.state(attempt.student_id).observe(attempt.skill_ids, attempt.correct, params_for(question))
        self.answered[attempt.student_id].add(attempt.question_id)

    def mastered(self, student_id: str, skill_id: str) -> bool:
        return self.get(student_id, skill_id) >= MASTERED

    def next_skill(self, student_id: str) -> str | None:
        """The first unmastered skill in teaching order; a weak prerequisite of it comes first."""
        for skill_id in self.course.skill_order:
            if self.mastered(student_id, skill_id) or not self._unanswered(student_id, skill_id):
                continue
            for before in self.course.prerequisites.get(skill_id, ()):
                if (before in self.state(student_id).mastery and self.get(student_id, before) < WEAK_PREREQUISITE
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
                for s in self.course.skill_order if s in self.state(student_id).mastery]
