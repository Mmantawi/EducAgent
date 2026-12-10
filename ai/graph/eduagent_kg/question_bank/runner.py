"""Run the question bank over a whole book. Model answers are cached per lesson, so a stopped
run resumes, and changed checks re-run on the saved answers without calling the model again."""

import csv
import hashlib
import json
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from eduagent_kg.extraction.provider import TransientProviderError
from eduagent_kg.files import write_json_atomic
from eduagent_kg.schemas.documents import TextbookSection

from .assemble import assemble_questions, is_kt_ready
from .model import QuestionModel, parse_questions
from .prompt import PROMPT_VERSION, build_question_prompt
from .schemas import Question, SkillRef

LOGGER = logging.getLogger(__name__)


@dataclass
class SectionResult:
    section: TextbookSection
    questions: list[Question] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cached: bool = False
    error: str | None = None


class QuestionBankRunner:
    def __init__(self, model: QuestionModel, output: Path, *, concurrency: int = 2, max_retries: int = 3,
                 backoff_seconds: float = 2.0, sleeper=None) -> None:
        self.model = model
        self.output = output
        self.concurrency = max(1, concurrency)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.sleeper = sleeper

    def run(self, sections: list[TextbookSection], skills: dict[str, list[SkillRef]],
            descriptions: dict[str, str], *, force: bool = False) -> dict:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            results = list(pool.map(
                lambda s: self._section(s, skills.get(s.section_id, []), descriptions, force), sections,
            ))
        questions = [q for result in results for q in result.questions]
        lines = "".join(q.model_dump_json() + "\n" for q in questions)
        (self.output / "question-bank.jsonl").write_text(lines, encoding="utf-8", newline="\n")
        write_review_sheet(self.output / "review.csv", questions)
        report = build_report(results, skills, self.model.model_name)
        write_json_atomic(self.output / "report.json", report)
        return report

    def _section(self, section: TextbookSection, skills: list[SkillRef], descriptions: dict[str, str],
                 force: bool) -> SectionResult:
        result = SectionResult(section)
        prompt = build_question_prompt(section, skills, descriptions)
        key = hashlib.sha256("|".join((PROMPT_VERSION, self.model.model_name, prompt)).encode("utf-8")).hexdigest()
        name = "".join(c if c.isalnum() or c in "-_." else "_" for c in section.section_id)
        raw_path, error_path = self.output / "raw" / f"{name}.json", self.output / "errors" / f"{name}.json"
        saved = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.is_file() else {}
        try:
            if not force and saved.get("cache_key") == key:
                raw_text, warnings, result.cached = saved["raw_text"], saved.get("warnings", []), True
            else:
                raw_text, warnings = self._ask(prompt, len(skills))
                write_json_atomic(raw_path, {"section_id": section.section_id, "lesson": section.heading,
                                             "model": self.model.model_name, "prompt_version": PROMPT_VERSION,
                                             "cache_key": key, "raw_text": raw_text, "warnings": warnings})
            result.warnings = list(warnings)
            drafts = parse_questions(raw_text, result.warnings)
            result.questions, result.dropped = assemble_questions(section, drafts, skills, model=self.model.model_name)
            error_path.unlink(missing_ok=True)
        except Exception as exc:  # one lesson failing must not stop the book
            LOGGER.error("Question extraction failed for %s: %s", section.section_id, exc)
            result.error = f"{type(exc).__name__}: {exc}"
            write_json_atomic(error_path, {"section_id": section.section_id, "error": result.error,
                                           "raw_text": getattr(exc, "raw_text", None)})
        return result

    def _ask(self, prompt: str, skill_count: int) -> tuple[str, list[str]]:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self.model.ask(prompt, skill_count)
            except TransientProviderError:
                if attempt > self.max_retries:
                    raise
                (self.sleeper or time.sleep)(self.backoff_seconds * 2 ** (attempt - 1))


def build_report(results: list[SectionResult], skills: dict[str, list[SkillRef]], model: str) -> dict:
    questions = [q for r in results for q in r.questions]
    used = {s.canonical_id for q in questions if is_kt_ready(q) for s in q.skills}
    lesson_skills = {s.canonical_id: s for r in results for s in skills.get(r.section.section_id, [])}
    count = lambda attribute: dict(Counter(getattr(q, attribute).value for q in questions))  # noqa: E731
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "lessons": len(results),
        "lessons_failed": sum(r.error is not None for r in results),
        "questions": len(questions),
        "kt_ready": sum(map(is_kt_ready, questions)),
        "gradable": sum(q.gradable for q in questions),
        "dropped": sum(len(r.dropped) for r in results),
        "by_answer_type": count("answer_type"),
        "by_kind": count("kind"),
        "by_answer_source": count("answer_source"),
        "by_answer_check": count("answer_check"),
        "needs_figure": sum(q.needs_figure for q in questions),
        "no_skill": sum(not q.skills for q in questions),
        "approximate_quote": sum(q.quote_match == "approximate" for q in questions),
        # Knowledge tracing can't estimate a skill nobody is asked about.
        "skills_without_kt_ready_questions": sorted(
            s.name for cid, s in lesson_skills.items() if cid not in used
        ),
        "skill_coverage": f"{len(used & set(lesson_skills))}/{len(lesson_skills)}",
        "sections": [
            {"section_id": r.section.section_id, "lesson": r.section.heading,
             "pages": f"{r.section.page_start}-{r.section.page_end}", "questions": len(r.questions),
             "kt_ready": sum(map(is_kt_ready, r.questions)), "cached": r.cached, "error": r.error,
             "warnings": r.warnings, "dropped": r.dropped}
            for r in results
        ],
    }


REVIEW_COLUMNS = [
    "question_id", "lesson", "pages", "position", "question", "answer_type", "choices", "answer",
    "answer_source", "answer_check", "kind", "needs_figure", "gradable", "kt_ready", "skills",
    "source_text", "warnings", "review_status", "reviewer_note",
]


def write_review_sheet(path: Path, questions: list[Question]) -> None:
    """A sheet for a teacher: fill review_status (approved / fix / reject) and reviewer_note."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:  # BOM so Excel reads Arabic
        writer = csv.DictWriter(stream, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for q in questions:
            writer.writerow({
                "question_id": q.question_id, "lesson": q.lesson, "pages": f"{q.page_start}-{q.page_end}",
                "position": q.position, "question": q.question, "answer_type": q.answer_type.value,
                "choices": " | ".join(q.choices), "answer": q.answer, "answer_source": q.answer_source.value,
                "answer_check": q.answer_check.value, "kind": q.kind.value, "needs_figure": q.needs_figure,
                "gradable": q.gradable, "kt_ready": is_kt_ready(q),
                "skills": " | ".join(s.name for s in q.skills), "source_text": q.source_text,
                "warnings": " | ".join(q.warnings), "review_status": "", "reviewer_note": "",
            })
