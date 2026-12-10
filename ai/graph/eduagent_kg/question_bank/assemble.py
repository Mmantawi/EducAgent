"""Turn the model's drafts into checked questions, and find each lesson's skills in the graph."""

import json
from pathlib import Path

from eduagent_kg.schemas.documents import TextbookSection

from .checks import (
    answers_match, evaluate_expression, is_calculation, format_number, make_question_id, normalize_text,
    numbers_missing_from, parse_number, quote_match,
)
from .prompt import PROMPT_VERSION, skill_label
from .schemas import AnswerCheck, AnswerSource, AnswerType, Question, QuestionDraft, QuestionKind, SkillRef

LEARNING_TYPES = {"Concept", "Skill"}
MAX_SHORT_ANSWER_WORDS = 3  # longer short_text answers are phrased too freely to mark by code


def load_lesson_skills(graph_path: Path) -> tuple[dict[str, list[SkillRef]], dict[str, str]]:
    """Concepts and skills of each section (from their provenance), and their descriptions.

    Reads the graph as plain JSON so graphs from older pipeline versions still load.
    Skills come first because questions practise skills more often than concepts.
    """
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    by_section: dict[str, list[SkillRef]] = {}
    descriptions: dict[str, str] = {}
    nodes = sorted(
        (n for n in graph.get("nodes", []) if n.get("node_type") in LEARNING_TYPES),
        key=lambda n: (n["node_type"] != "Skill", n["name"].casefold()),
    )
    for node in nodes:
        ref = SkillRef(canonical_id=node["canonical_id"], name=node["name"], node_type=node["node_type"])
        if node.get("description"):
            descriptions[ref.canonical_id] = node["description"]
        for section_id in dict.fromkeys(p["section_id"] for p in node.get("provenance", [])):
            by_section.setdefault(section_id, []).append(ref)
    return by_section, descriptions


def assemble_questions(
    section: TextbookSection, drafts: list[QuestionDraft], skills: list[SkillRef], *, model: str,
) -> tuple[list[Question], list[str]]:
    """Check each draft. Returns the kept questions and why any were dropped."""
    kept: list[Question] = []
    dropped: list[str] = []
    seen: set[str] = set()
    labels = {skill_label(i): skill for i, skill in enumerate(skills)}
    for number, draft in enumerate(drafts, start=1):
        match = quote_match(draft.source_text, section.text)
        if match is None:
            dropped.append(f"Question {number} dropped: its quote is not in the lesson: {draft.source_text[:80]!r}")
            continue
        key = normalize_text(draft.question)
        if key in seen:
            dropped.append(f"Question {number} dropped: repeats an earlier question")
            continue
        seen.add(key)
        warnings: list[str] = []
        if match == "approximate":
            warnings.append("Quote only approximately matches the lesson text")

        chosen = []
        for label in dict.fromkeys(draft.skill_ids):
            if label in labels:
                chosen.append(labels[label])
            else:
                warnings.append(f"Unknown skill id {label!r} ignored")
        if not chosen:
            warnings.append("No skill tagged")

        choices = draft.choices if draft.answer_type == AnswerType.MULTIPLE_CHOICE else []
        if draft.answer_type == AnswerType.MULTIPLE_CHOICE and len(choices) < 2:
            warnings.append("Multiple choice with fewer than two options")
        answer = draft.answer.strip()
        if draft.answer_type == AnswerType.OPEN:
            answer = ""
        source = (AnswerSource.TEXTBOOK if draft.answer_in_text else AnswerSource.MODEL) if answer else AnswerSource.NONE
        if source == AnswerSource.TEXTBOOK and quote_match(answer, section.text) is None:
            warnings.append("Answer marked as printed in the lesson, but it is not in the text")
            source = AnswerSource.MODEL
        if choices and answer and normalize_text(answer) not in {normalize_text(c) for c in choices}:
            warnings.append("Answer is not one of the choices")

        check, answer, source, expression = _check_arithmetic(draft, answer, source, warnings)

        gradable = bool(answer) and draft.answer_type != AnswerType.OPEN and check != AnswerCheck.MISMATCH
        kept.append(Question(
            grade=section.grade, subject=section.subject, original_language=section.original_language,
            question_id=make_question_id(section.book_id, section.section_id, draft.source_text, draft.question),
            book_id=section.book_id, document_id=section.document_id, section_id=section.section_id,
            lesson=section.heading, heading_path=list(section.heading_path),
            page_start=section.page_start, page_end=section.page_end, position=len(kept) + 1,
            source_text=draft.source_text.strip(), question=draft.question.strip(),
            answer_type=draft.answer_type, choices=choices, answer=answer, answer_source=source,
            answer_check=check, expression=expression, kind=draft.kind, needs_figure=draft.needs_figure,
            gradable=gradable, skills=chosen, quote_match=match, warnings=warnings,
            model=model, prompt_version=PROMPT_VERSION,
        ))
    return kept, dropped


def _check_arithmetic(draft: QuestionDraft, answer: str, source: AnswerSource, warnings: list[str]):
    expression = draft.expression.strip()
    if draft.answer_type != AnswerType.NUMBER or not expression:
        return AnswerCheck.NOT_CHECKED, answer, source, expression
    if not is_calculation(expression):
        # The model sometimes writes the answer itself ("5") here: that checks nothing.
        warnings.append(f"Expression is not a calculation: {expression!r}")
        return AnswerCheck.NOT_CHECKED, answer, source, ""
    computed = evaluate_expression(expression)
    if computed is None:
        warnings.append(f"Expression could not be evaluated: {expression!r}")
        return AnswerCheck.NOT_CHECKED, answer, source, expression
    missing = numbers_missing_from(expression, draft.question, draft.source_text)
    if missing:
        warnings.append(f"Expression uses numbers not in the question: {', '.join(missing)}")
        return AnswerCheck.NOT_CHECKED, answer, source, expression
    if not answer:
        return AnswerCheck.VERIFIED, format_number(computed), AnswerSource.COMPUTED, expression
    given = parse_number(answer)
    if given is None:
        warnings.append("Answer has no single number to compare with the expression")
        return AnswerCheck.NOT_CHECKED, answer, source, expression
    match, rounded = answers_match(given, computed)
    if not match:
        warnings.append(f"Answer {answer!r} but {expression} = {format_number(computed)}")
        return AnswerCheck.MISMATCH, answer, source, expression
    if rounded:
        warnings.append(f"Answer matches {expression} = {format_number(computed)} only after rounding")
    return AnswerCheck.VERIFIED, answer, source, expression


def is_kt_ready(question: Question) -> bool:
    """Usable for knowledge tracing as it stands: answerable alone, gradable, tagged, no figure."""
    return (question.kind == QuestionKind.EXERCISE and question.gradable and bool(question.skills)
            and not question.needs_figure)


def auto_gradable(question: Question) -> bool:
    """Code can mark a student's typed answer: a number, an option, or a short answer."""
    if question.answer_type == AnswerType.SHORT_TEXT:
        return len(question.answer.split()) <= MAX_SHORT_ANSWER_WORDS
    return question.answer_type in (AnswerType.NUMBER, AnswerType.MULTIPLE_CHOICE)
