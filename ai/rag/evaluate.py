"""Measure retrieval on a question set: hit rate and MRR, as in CurriculumRAG.ipynb.

Each question names its textbook (``source``) and what counts as correct, either:
- ``lessons``: lesson numbers such as "8-1", which survive re-parsing; or
- ``pages``: PDF pages. A hit is any section whose page range includes one. Ranges cover
  several pages, so these scores are more lenient than the notebook's exact-page scores.

Questions about a textbook that isn't in the index are skipped, not counted as misses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai.rag.chunking import Chunk
from ai.rag.search import CurriculumRetriever

DEFAULT_QUESTIONS = Path(__file__).with_name("eval_questions.json")


@dataclass
class EvalResult:
    total: int = 0
    skipped: int = 0
    hits: int = 0
    reciprocal_ranks: float = 0.0
    misses: List[Tuple[str, List[str]]] = field(default_factory=list)  # question, what came back

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def mrr(self) -> float:
        return self.reciprocal_ranks / self.total if self.total else 0.0


def load_questions(path: Path = DEFAULT_QUESTIONS) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_correct(chunk: Chunk, question: Dict[str, Any]) -> bool:
    if chunk.source != question["source"]:
        return False
    if "lessons" in question:
        return chunk.heading_path[-1].split(" ")[0] in question["lessons"]
    return any(chunk.page_start <= page <= chunk.page_end for page in question["pages"])


def evaluate(
    retriever: CurriculumRetriever, questions: Optional[List[Dict[str, Any]]] = None,
    k: int = 4, method: str = "hybrid", grade_filter: bool = False,
) -> EvalResult:
    grades = {chunk.source: chunk.grade for chunk in retriever.chunks}
    result = EvalResult()
    for question in load_questions() if questions is None else questions:
        if question["source"] not in grades:
            result.skipped += 1
            continue
        result.total += 1
        grade = grades[question["source"]] if grade_filter else None
        found = [hit.chunk for hit in retriever.search(question["question"], k, grade, method)]
        rank = next((i for i, c in enumerate(found, 1) if is_correct(c, question)), None)
        if rank:
            result.hits += 1
            result.reciprocal_ranks += 1 / rank
        else:
            result.misses.append((question["question"], [c.heading_path[-1] for c in found]))
    return result
