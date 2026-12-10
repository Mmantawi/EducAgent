"""More practice questions for skills the textbook gives too few of.

The tracer needs a few gradable questions per skill to see mastery. For each lesson, the model
writes new questions for that lesson's skills that have fewer than TARGET_PER_SKILL, in the
lesson's style and number range. No question reaches the bank unchecked:

- an arithmetic answer must match its expression, recomputed exactly in code;
- every other answer must match a second, blind solve: the model answers the questions again
  without seeing its own answers, and only agreeing answers are kept;
- multiple choice answers must be one of the options, short answers at most 3 words;
- a question that repeats one already in the bank is dropped.

Generated questions are marked ``origin="generated"`` and start ``unreviewed``, like the rest.

    python -m eduagent_kg.question_bank.variants --books g4t1 --base-url http://localhost:8000/v1
"""

import argparse
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.files import write_json_atomic
from eduagent_kg.resolution.book_prerequisites import OpenAICompatibleJudge, parse_answer
from eduagent_kg.schemas.documents import TextbookSection

from .assemble import MAX_SHORT_ANSWER_WORDS, auto_gradable, is_kt_ready, load_lesson_skills
from .checks import (
    answers_match, evaluate_expression, is_calculation, make_question_id, normalize_text,
    numbers_missing_from, parse_number, same_answer,
)
from .prompt import clean_lesson_text, skill_label
from .runner import write_review_sheet
from .schemas import AnswerCheck, AnswerSource, AnswerType, Question, QuestionKind, SkillRef

PROMPT_VERSION = "question-variants-v1"
TARGET_PER_SKILL = 4  # gradable questions per skill the tracer should have
EXTRA = 2             # ask for a couple more than needed: some fail the checks
MAX_PER_SKILL = 6
EXAMPLES = 8          # the lesson's own questions shown as a style guide
GENERATED = "generated"
LOGGER = logging.getLogger(__name__)

TYPES = [AnswerType.NUMBER.value, AnswerType.MULTIPLE_CHOICE.value, AnswerType.SHORT_TEXT.value]


def generation_schema(labels: list[str]) -> dict:
    item = {
        "type": "object",
        "properties": {
            "skill_id": {"type": "string", "enum": labels},
            "question": {"type": "string"},
            "answer_type": {"type": "string", "enum": TYPES},
            "choices": {"type": "array", "items": {"type": "string"}},
            "answer": {"type": "string"},
            "expression": {"type": "string"},
        },
        "required": ["skill_id", "question", "answer_type", "choices", "answer", "expression"],
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {"questions": {"type": "array", "items": item}},
            "required": ["questions"], "additionalProperties": False}


# The blind solve lists every correct option of a multiple choice question, so a question with
# two correct options (7 × 4 + 7 × 5 and 7 × 4 + 5 × 7) is caught: v1 asked for one answer and
# the model picked the same one both times. Versioned apart from generation so re-solving
# doesn't ask for new questions.
SOLVE_VERSION = "question-variants-solve-v2"
SOLVE_SCHEMA = {
    "type": "object",
    "properties": {"answers": {"type": "array", "items": {
        "type": "object",
        "properties": {"number": {"type": "integer"}, "answers": {"type": "array", "items": {"type": "string"}}},
        "required": ["number", "answers"], "additionalProperties": False}}},
    "required": ["answers"], "additionalProperties": False,
}


@dataclass
class LessonPlan:
    section: TextbookSection
    needs: dict[str, int]          # canonical skill id -> how many more questions it needs
    skills: list[SkillRef]         # the skills in ``needs``, in prompt order (S1, S2, ...)
    examples: list[Question]
    existing: set[str]             # normalized questions already in the bank


@dataclass
class LessonResult:
    section: TextbookSection
    questions: list[Question] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    error: str | None = None


def plan_lessons(sections: list[TextbookSection], bank: list[Question], lesson_skills: dict[str, list[SkillRef]],
                 target: int = TARGET_PER_SKILL) -> list[LessonPlan]:
    """Each skill is topped up once, in the first lesson that teaches it."""
    have = Counter(s.canonical_id for q in bank if is_kt_ready(q) and auto_gradable(q) for s in q.skills)
    by_section = defaultdict(list)
    for q in bank:
        by_section[q.section_id].append(q)
    planned: set[str] = set()
    plans = []
    for section in sections:
        needs, skills = {}, []
        for skill in lesson_skills.get(section.section_id, []):
            if skill.canonical_id in planned or have[skill.canonical_id] >= target:
                continue
            planned.add(skill.canonical_id)
            needs[skill.canonical_id] = target - have[skill.canonical_id]
            skills.append(skill)
        if not skills:
            continue
        own = by_section[section.section_id]
        examples = [q for q in own if is_kt_ready(q) and auto_gradable(q)][:EXAMPLES]
        plans.append(LessonPlan(section, needs, skills, examples, {normalize_text(q.question) for q in bank}))
    return plans


def build_generation_prompt(plan: LessonPlan, descriptions: dict[str, str]) -> str:
    section = plan.section
    skill_lines = "\n".join(
        f"- {skill_label(i)}: {skill.name}"
        + (f" ({descriptions[skill.canonical_id]})" if descriptions.get(skill.canonical_id) else "")
        + f": write {min(MAX_PER_SKILL, plan.needs[skill.canonical_id] + EXTRA)}"
        for i, skill in enumerate(plan.skills)
    )
    examples = "\n".join(f"- {q.question} (answer: {q.answer})" for q in plan.examples) or "(none)"
    return f"""You write practice questions for a Grade {section.grade} {section.subject} lesson.

Lesson: {" > ".join(section.heading_path) or section.heading}

Lesson text:
\"\"\"
{clean_lesson_text(section.text)}
\"\"\"

Questions the lesson already asks (match their style and number sizes; do not repeat them):
{examples}

Write NEW questions for each skill below, as many as it says. Each question must:
- practise that skill directly, at this grade's level, like the lesson does;
- be answerable alone in writing, with one short correct answer: no pictures, number lines,
  grids, tables or materials, no "explain" or "show";
- include every number it needs, and use new numbers, not the examples' numbers.

Fields:
- skill_id: the skill it practises.
- answer_type: "number" (one number, decimal or fraction), "multiple_choice" (2 to 4 options in
  choices, the answer exactly one of them) or "short_text" (a symbol such as <, > or =, or at
  most 3 words).
- answer: the correct answer.
- expression: for a "number" answer that is a calculation, the calculation with + - × ÷ that
  gives it, using only numbers from the question (for example "(45 - 9) ÷ 4"); otherwise "".

If a skill cannot be practised with a short written question (it is only a word to know, or
needs a picture), write none for it.

Skills:
{skill_lines}

Return only JSON: {{"questions": [...]}}"""


def build_solve_prompt(section: TextbookSection, questions: list[dict]) -> str:
    lines = []
    for number, item in enumerate(questions, start=1):
        options = f" Options: {' | '.join(item['choices'])}" if item.get("choices") else ""
        lines.append(f"{number}. {item['question']}{options}")
    return f"""Answer these Grade {section.grade} {section.subject} questions. For each, give only the final
answer: a number, or a symbol or a few words. For a question with options, check every option
and list ALL the options that are correct, exactly as written (usually just one).

{chr(10).join(lines)}

Return only JSON: {{"answers": [{{"number": 1, "answers": ["..."]}}, ...]}}"""


def solve_agrees(item: dict, answer: str, solved: list[str]) -> str | None:
    """Why the blind solve rejects the question, or None when it confirms the answer."""
    solved = [s for s in solved if s.strip()]
    if item["answer_type"] == AnswerType.MULTIPLE_CHOICE.value:
        if len(solved) != 1:
            return "options: not exactly one correct"
        return None if same_answer(answer, solved[0], True) else "blind solve disagrees"
    numeric = item["answer_type"] == AnswerType.NUMBER.value
    return None if solved and same_answer(answer, solved[0], numeric) else "blind solve disagrees"


def check_item(item: dict, existing: set[str]) -> tuple[str | None, AnswerCheck, AnswerSource, str, str]:
    """(why it is dropped or None, check, source, answer, expression) before the blind solve."""
    question, answer = str(item.get("question", "")).strip(), str(item.get("answer", "")).strip()
    kind, choices = item.get("answer_type"), [str(c).strip() for c in item.get("choices") or []]
    expression = str(item.get("expression", "")).strip()
    if not question or not answer:
        return "no question or no answer", AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if normalize_text(question) in existing:
        return "repeats a question in the bank", AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if kind == AnswerType.MULTIPLE_CHOICE.value:
        if not 2 <= len(choices) <= 4 or not any(same_answer(c, answer, True) for c in choices):
            return "answer is not one of 2-4 options", AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if kind == AnswerType.SHORT_TEXT.value and len(answer.split()) > MAX_SHORT_ANSWER_WORDS:
        return "short answer longer than 3 words", AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if kind != AnswerType.NUMBER.value or not expression:
        return None, AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if not is_calculation(expression) or numbers_missing_from(expression, question):
        return None, AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    computed, given = evaluate_expression(expression), parse_number(answer)
    if computed is None or given is None:
        return None, AnswerCheck.NOT_CHECKED, AnswerSource.MODEL, answer, ""
    if not answers_match(given, computed)[0]:
        return "answer does not match its expression", AnswerCheck.MISMATCH, AnswerSource.MODEL, answer, expression
    return None, AnswerCheck.VERIFIED, AnswerSource.MODEL, answer, expression


class VariantRunner:
    def __init__(self, judge, output: Path, *, concurrency: int = 4) -> None:
        self.judge = judge
        self.output = Path(output)
        self.concurrency = max(1, concurrency)

    def run(self, plans: list[LessonPlan], descriptions: dict[str, str]) -> dict:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            results = list(pool.map(lambda plan: self._lesson(plan, descriptions), plans))
        questions = [q for r in results for q in r.questions]
        (self.output / "generated-questions.jsonl").write_text(
            "".join(q.model_dump_json() + "\n" for q in questions), encoding="utf-8", newline="\n")
        write_review_sheet(self.output / "generated-review.csv", questions)
        dropped = sum((r.dropped for r in results), Counter())
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": self.judge.model_name, "prompt_version": f"{PROMPT_VERSION}+{SOLVE_VERSION}",
            "lessons": len(plans), "lessons_failed": sum(r.error is not None for r in results),
            "skills_asked": sum(len(p.skills) for p in plans),
            "skills_given_questions": len({s.canonical_id for q in questions for s in q.skills}),
            "questions": len(questions),
            "by_answer_check": dict(Counter(q.answer_check.value for q in questions)),
            "by_answer_type": dict(Counter(q.answer_type.value for q in questions)),
            "dropped": dict(dropped),
            "failed": {r.section.section_id: r.error for r in results if r.error},
        }
        write_json_atomic(self.output / "generated-report.json", report)
        return report

    def _lesson(self, plan: LessonPlan, descriptions: dict[str, str]) -> LessonResult:
        result = LessonResult(plan.section)
        labels = {skill_label(i): skill for i, skill in enumerate(plan.skills)}
        try:
            items = self._ask("generate", plan.section, build_generation_prompt(plan, descriptions),
                              generation_schema(list(labels)), "questions")
            seen = set(plan.existing)
            kept: list[tuple[dict, AnswerCheck, AnswerSource, str, str]] = []
            per_skill: Counter = Counter()
            for item in items:
                skill = labels.get(str(item.get("skill_id")))
                why, check, source, answer, expression = check_item(item, seen)
                if skill is None:
                    why = why or "unknown skill"
                elif per_skill[skill.canonical_id] >= plan.needs[skill.canonical_id] + EXTRA:
                    why = why or "more than asked for"
                if why:
                    result.dropped[why] += 1
                    continue
                seen.add(normalize_text(str(item["question"])))
                per_skill[skill.canonical_id] += 1
                kept.append(({**item, "skill": skill}, check, source, answer, expression))
            unchecked = [n for n, entry in enumerate(kept) if entry[1] != AnswerCheck.VERIFIED]
            solved = {}
            if unchecked:
                prompt = build_solve_prompt(plan.section, [kept[n][0] for n in unchecked])
                answers = self._ask("solve", plan.section, prompt, SOLVE_SCHEMA, "answers", SOLVE_VERSION)
                by_number = {a.get("number"): [str(x) for x in a.get("answers") or []] for a in answers}
                solved = {n: by_number.get(i, []) for i, n in enumerate(unchecked, start=1)}
            position = 1000
            for n, (item, check, source, answer, expression) in enumerate(kept):
                warnings = []
                if check != AnswerCheck.VERIFIED:
                    why = solve_agrees(item, answer, solved.get(n, []))
                    if why:
                        result.dropped[why] += 1
                        continue
                    warnings.append("Generated: a second, blind solve gave the same answer")
                else:
                    warnings.append(f"Generated: answer recomputed from {expression}")
                position += 1
                result.questions.append(self._question(plan.section, item, answer, expression, check, source,
                                                       position, warnings))
        except Exception as exc:  # one lesson failing must not stop the book
            LOGGER.error("Variants failed for %s: %s", plan.section.section_id, exc)
            result.error = f"{type(exc).__name__}: {exc}"[:300]
        return result

    def _question(self, section, item, answer, expression, check, source, position, warnings) -> Question:
        kind = AnswerType(item["answer_type"])
        return Question(
            grade=section.grade, subject=section.subject, original_language=section.original_language,
            question_id=make_question_id(section.book_id, section.section_id, GENERATED, item["question"]),
            book_id=section.book_id, document_id=section.document_id, section_id=section.section_id,
            lesson=section.heading, heading_path=section.heading_path, page_start=section.page_start,
            page_end=section.page_end, position=position, source_text="", question=str(item["question"]).strip(),
            answer_type=kind, choices=[str(c).strip() for c in item.get("choices") or []]
            if kind == AnswerType.MULTIPLE_CHOICE else [],
            answer=answer, answer_source=source, answer_check=check, expression=expression,
            kind=QuestionKind.EXERCISE, needs_figure=False, gradable=True, skills=[item["skill"]],
            quote_match=GENERATED, origin=GENERATED, warnings=warnings, model=self.judge.model_name,
            prompt_version=f"{PROMPT_VERSION}+{SOLVE_VERSION}",
        )

    def _ask(self, step: str, section: TextbookSection, prompt: str, schema: dict, key: str,
             version: str = PROMPT_VERSION) -> list[dict]:
        cache_key = hashlib.sha256(f"{version}|{self.judge.model_name}|{prompt}".encode()).hexdigest()
        name = re.sub(r"[^A-Za-z0-9_-]", "_", section.section_id)
        path = self.output / "generated-raw" / f"{name}.{step}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("cache_key") == cache_key:
                return _items(saved["raw"], key)
        raw = self.judge.complete(prompt, schema)
        items = _items(raw, key)  # don't cache an answer that can't be read
        write_json_atomic(path, {"cache_key": cache_key, "section_id": section.section_id, "raw": raw})
        return items


def _items(raw: str, key: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    items = data.get(key) if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"answer has no '{key}' list")
    return [i for i in items if isinstance(i, dict)]


def main(argv: list[str] | None = None, *, judge=None) -> int:
    from .cli import BOOKS, sections_to_textbook

    configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Write checked practice questions for skills with too few.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true")
    which.add_argument("--books", nargs="+", choices=sorted(BOOKS))
    which.add_argument("--sections", type=Path, help="Sections JSONL of one book")
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--output", type=Path, help="The book's question_bank folder (with --sections)")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="qwen3-14b")
    parser.add_argument("--api-key", default="not-needed")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--max-lessons", type=int, help="Only the first N lessons that need questions")
    args = parser.parse_args(argv)
    if args.sections and not (args.graph and args.output):
        parser.error("--sections needs --graph and --output")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    judge = judge or OpenAICompatibleJudge(args.base_url, args.model, args.api_key, max_tokens=args.max_tokens)
    books = {"book": (args.sections, args.graph, args.output)} if args.sections else \
        {name: BOOKS[name] for name in (args.books or BOOKS)}

    failures = 0
    for name, (sections_path, graph_path, output) in books.items():
        output = Path(output)
        bank_path = output / "question-bank.jsonl"
        if not bank_path.is_file():
            print(f"[{name}] SKIPPED: no {bank_path}")
            failures += 1
            continue
        sections = sections_to_textbook(Path(sections_path)).sections
        bank = [Question.model_validate_json(line) for line in bank_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        lesson_skills, descriptions = load_lesson_skills(Path(graph_path))
        plans = plan_lessons(sections, bank, lesson_skills)[:args.max_lessons]
        report = VariantRunner(judge, output, concurrency=args.concurrency).run(plans, descriptions)
        print(f"[{name}] {report['questions']} new questions for {report['skills_given_questions']} of "
              f"{report['skills_asked']} skills ({report['by_answer_check']}); dropped {report['dropped']}")
        failures += report["lessons_failed"] > 0
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
