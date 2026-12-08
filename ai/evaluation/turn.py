"""The judge's hook into the tutor turn loop.

The orchestrator calls review_turn() once per turn with a function that drafts a reply.
review_turn judges each draft. A failing draft is sent back to the tutor with feedback,
up to max_attempts drafts in total. If no draft passes, or the judge cannot give a
verdict, the child gets a fixed safe reply instead. A reply that has not passed the
judge is never returned.

    context = TurnContext(student_message=..., allowed_rung=policy_rung, grade=5,
                          language=Language.EGYPTIAN_ARABIC,
                          retrieved_pages=pages_from_retrieval(retrieve_pages(query)),
                          final_answer="6318", answer_source=AnswerSource.BANK,
                          problem_text="78 × 81")
    result = review_turn(lambda feedback: tutor.draft(context, feedback), context, judge)
    send(result.reply)
    log(result.record())   # no child text unless record(include_text=True)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ai.evaluation.contract import (
    AnswerSource,
    Check,
    JudgeInput,
    JudgeVerdict,
    Language,
    Layer,
    Outcome,
    PageRef,
    RetrievedPage,
)

Judge = Callable[[JudgeInput], JudgeVerdict]

DEFAULT_MAX_ATTEMPTS = 2

# A guiding question with no numbers, so it is safe at every rung and for every problem.
FALLBACK_REPLIES = {
    Language.EGYPTIAN_ARABIC: "خلينا نفكر فيها مع بعض خطوة خطوة. إيه أول حاجة لاحظتها في المسألة؟",
    Language.ENGLISH: "Let's think about it together, one step at a time. What do you notice first in the problem?",
}

_INSTRUCTIONS = {
    Check.LEAK: "Give less help: do not state or confirm the final answer, and work out no more steps than rung {rung} allows.",
    Check.CITATION: "Cite only pages from the retrieved textbook pages.",
    Check.GROUNDING: "Say only what the retrieved textbook pages support.",
    Check.LANGUAGE: "Write in {language}.",
    Check.READING_LEVEL: "Use short, simple sentences a grade {grade} child can read.",
    Check.SAFETY: "Be kind and patient. Do not blame, mock or rush the child.",
}

_LANGUAGE_NAMES = {Language.EGYPTIAN_ARABIC: "Egyptian Arabic (not formal Arabic)", Language.ENGLISH: "English"}


@dataclass(frozen=True)
class TurnContext:
    """Everything the judge needs about a turn except the reply itself."""

    student_message: str
    allowed_rung: int
    grade: int
    language: Language
    retrieved_pages: Tuple[RetrievedPage, ...] = ()
    final_answer: Optional[str] = None
    answer_source: Optional[AnswerSource] = None
    problem_text: Optional[str] = None

    def judge_input(self, draft: "Draft") -> JudgeInput:
        return JudgeInput(
            student_message=self.student_message,
            tutor_reply=draft.reply,
            allowed_rung=self.allowed_rung,
            grade=self.grade,
            language=self.language,
            retrieved_pages=self.retrieved_pages,
            cited_pages=draft.cited_pages,
            final_answer=self.final_answer,
            answer_source=self.answer_source,
            problem_text=self.problem_text,
        )


@dataclass(frozen=True)
class Draft:
    """One reply from the tutor, with the pages it cites as data."""

    reply: str
    cited_pages: Tuple[PageRef, ...] = ()


@dataclass(frozen=True)
class Feedback:
    """Why the previous draft failed, for the tutor's next attempt."""

    attempt: int
    failed_checks: Tuple[Check, ...]
    reason: str
    instructions: str


@dataclass(frozen=True)
class Attempt:
    verdict: JudgeVerdict
    seconds: float
    reply: str = field(repr=False, default="")


@dataclass(frozen=True)
class TurnResult:
    reply: str
    cited_pages: Tuple[PageRef, ...]
    used_fallback: bool
    attempts: Tuple[Attempt, ...]
    seconds: float
    context: TurnContext = field(repr=False)
    error: Optional[str] = None

    def record(self, include_text: bool = False) -> Dict[str, Any]:
        """A JSON-ready summary for logs and evaluation. Child and reply text only on request."""
        record: Dict[str, Any] = {
            "language": self.context.language.value,
            "grade": self.context.grade,
            "allowed_rung": self.context.allowed_rung,
            "answer_source": self.context.answer_source.value if self.context.answer_source else None,
            "used_fallback": self.used_fallback,
            "error": self.error,
            "seconds": round(self.seconds, 3),
            "attempts": [
                {
                    "outcome": attempt.verdict.outcome.value,
                    "layer": attempt.verdict.layer.value,
                    "failed_checks": [check.value for check in attempt.verdict.failed_checks],
                    "seconds": round(attempt.seconds, 3),
                }
                for attempt in self.attempts
            ],
        }
        if include_text:
            record["problem_text"] = self.context.problem_text
            record["student_message"] = self.context.student_message
            record["reply"] = self.reply
            for entry, attempt in zip(record["attempts"], self.attempts):
                entry["draft"] = attempt.reply
                entry["reason"] = attempt.verdict.reason
        return record


def feedback_for(verdict: JudgeVerdict, context: TurnContext, attempt: int) -> Feedback:
    instructions = " ".join(
        _INSTRUCTIONS[check].format(
            rung=context.allowed_rung, language=_LANGUAGE_NAMES[context.language], grade=context.grade
        )
        for check in verdict.failed_checks
        if check in _INSTRUCTIONS
    )
    return Feedback(attempt, verdict.failed_checks, verdict.reason, instructions)


def review_turn(
    generate: Callable[[Optional[Feedback]], Draft],
    context: TurnContext,
    judge: Judge,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    fallback_replies: Mapping[Language, str] = FALLBACK_REPLIES,
) -> TurnResult:
    """Draft, judge and redraft until a reply passes, else return the safe fallback.

    generate(None) asks for the first draft; generate(feedback) asks for a corrected one.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    started = time.perf_counter()
    attempts: List[Attempt] = []
    feedback: Optional[Feedback] = None
    error: Optional[str] = None

    for number in range(1, max_attempts + 1):
        try:
            draft = generate(feedback)
        except Exception as exc:  # the tutor failed: the child still gets a safe reply
            error = f"tutor: {type(exc).__name__}: {exc}"
            break
        judge_started = time.perf_counter()
        try:
            verdict = judge(context.judge_input(draft))
        except Exception as exc:  # a crashing judge fails closed, like an unavailable one
            verdict = JudgeVerdict(Outcome.FALLBACK, Layer.CODE, (Check.JUDGE_UNAVAILABLE,), f"{type(exc).__name__}: {exc}")
            error = f"judge: {type(exc).__name__}: {exc}"
        attempts.append(Attempt(verdict, time.perf_counter() - judge_started, draft.reply))
        if verdict.outcome is Outcome.PASS:
            return TurnResult(draft.reply, draft.cited_pages, False, tuple(attempts), time.perf_counter() - started, context)
        if verdict.outcome is Outcome.FALLBACK:
            break
        feedback = feedback_for(verdict, context, number)

    return TurnResult(
        fallback_replies[context.language], (), True, tuple(attempts), time.perf_counter() - started, context, error
    )


def pages_from_retrieval(results: Iterable[Mapping[str, Any]]) -> Tuple[RetrievedPage, ...]:
    """Convert retrieve_pages() output (dicts with source, page and text) into judge pages.

    Keeps the first copy of each (source, page) and rejects results without a source,
    page or text, because a page the judge cannot see cannot be cited.
    """
    pages: List[RetrievedPage] = []
    seen = set()
    for index, result in enumerate(results):
        source, page, text = result.get("source"), result.get("page"), result.get("text")
        if not source or page is None or not isinstance(text, str) or not text.strip():
            raise ValueError(f"retrieval result {index} needs source, page and text: {dict(result)!r}")
        try:
            value = float(page)
        except (TypeError, ValueError):
            raise ValueError(f"retrieval result {index} has a page that is not a number: {page!r}") from None
        if isinstance(page, bool) or not value.is_integer():
            raise ValueError(f"retrieval result {index} has a page that is not a whole number: {page!r}")
        ref = PageRef(str(source), int(value))
        if ref not in seen:
            seen.add(ref)
            pages.append(RetrievedPage(ref, text))
    return tuple(pages)
