"""The attempt log: one line per answer a student gives. Keep every line: fitting BKT needs them."""

import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field


class Attempt(BaseModel):
    student_id: str
    question_id: str
    skill_ids: list[str] = Field(description="Canonical skill ids the question is tagged with")
    answer: str = Field(description="What the student typed or chose")
    correct: bool
    answered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AttemptLog:
    """Append-only JSON lines file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, attempt: Attempt) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(attempt.model_dump_json() + "\n")

    def read(self) -> list[Attempt]:
        if not self.path.exists():
            return []
        return [Attempt.model_validate(json.loads(line))
                for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
