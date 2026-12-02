"""Hybrid search (BM25 + embeddings), moved from CurriculumRAG.ipynb."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ai.rag.chunking import Chunk
from ai.rag.index import (
    DEFAULT_COLLECTION, DEFAULT_DB, Embedder, embed_texts, load_chunks, open_index,
)

METHODS = ("dense", "bm25", "hybrid")
STOPWORDS = set(
    "a an the and or of to in on for is are was be by with how do i what which does "
    "this that it as at from between my me can you your".split()
)


def stem(word: str) -> str:
    """Very light suffix stripping so "factorization", "factors" and "factor" match."""
    for suffix in ("ization", "ations", "ation", "ing", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> List[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        tokens = [tokenize(doc) for doc in docs]
        self.tf = [Counter(t) for t in tokens]
        self.len = np.array([len(t) for t in tokens], dtype=float)
        self.avg = self.len.mean() or 1.0
        df = Counter(word for t in tokens for word in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for word in tokenize(query):
            if word in self.idf:
                f = np.array([tf.get(word, 0) for tf in self.tf], dtype=float)
                total += self.idf[word] * f * (self.k1 + 1) / (f + norm)
        return total


def rrf(*rankings: Sequence[int], k: int = 60) -> List[Tuple[int, float]]:
    """Reciprocal rank fusion: combine rankings by position, not by score."""
    fused: Counter = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking):
            fused[item] += 1 / (k + position + 1)
    return fused.most_common()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class CurriculumRetriever:
    def __init__(self, collection, embed: Embedder = embed_texts) -> None:
        self.collection = collection
        self.embed = embed
        self.chunks = load_chunks(collection)
        self._position = {chunk.chunk_id: i for i, chunk in enumerate(self.chunks)}
        self._bm25 = BM25([chunk.indexed_text for chunk in self.chunks])

    @classmethod
    def open(
        cls, db_path: Path = DEFAULT_DB, collection: str = DEFAULT_COLLECTION,
        embed: Embedder = embed_texts,
    ) -> "CurriculumRetriever":
        return cls(open_index(db_path, collection), embed)

    def search(
        self, query: str, k: int = 4, grade: Optional[int] = None, method: str = "hybrid",
        candidates: int = 50,
    ) -> List[Hit]:
        """Best chunks. method: "dense" (embeddings), "bm25" (keywords) or "hybrid" (both)."""
        if method == "dense":
            ranked = self._dense(query, k, grade)
        elif method == "bm25":
            ranked = self._keywords(query, k, grade)
        elif method == "hybrid":
            ranked = rrf(
                [i for i, _ in self._dense(query, candidates, grade)],
                [i for i, _ in self._keywords(query, candidates, grade)],
            )[:k]
        else:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
        return [Hit(self.chunks[i], score) for i, score in ranked]

    def retrieve_pages(
        self, query: str, grade: Optional[int] = None, n_pages: int = 3, k: int = 12,
        method: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        """Lesson sections for the tutor, best first, in the shape ``pages_from_retrieval()``
        in ai/evaluation expects (source, page, text).

        Each result is a whole section and ``page`` is its first page (``page_end`` is its
        last). pages_from_retrieval() keeps one result per (source, page), so sections that
        start on the same page are merged here; otherwise it would drop all but the first.
        ``section_ids`` links each result to the knowledge graph.
        """
        results: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for hit in self.search(query, k, grade, method):
            chunk = hit.chunk
            key = (chunk.source, chunk.page_start)
            if key not in results:
                if len(results) == n_pages:
                    continue
                results[key] = {
                    "source": chunk.source, "page": chunk.page_start,
                    "page_end": chunk.page_end, "score": hit.score,
                    "section_ids": [chunk.section_id], "text": chunk.section_text,
                }
            elif chunk.section_id not in results[key]["section_ids"]:
                results[key]["section_ids"].append(chunk.section_id)
                results[key]["text"] += "\n\n" + chunk.section_text
                results[key]["page_end"] = max(results[key]["page_end"], chunk.page_end)
        return list(results.values())

    def _dense(self, query: str, n: int, grade: Optional[int]) -> List[Tuple[int, float]]:
        found = self.collection.query(
            query_embeddings=self.embed([query]), n_results=min(n, len(self.chunks)),
            where={"grade": grade} if grade else None, include=["distances"],
        )
        return [
            (self._position[chunk_id], 1 - distance)
            for chunk_id, distance in zip(found["ids"][0], found["distances"][0])
        ]

    def _keywords(self, query: str, n: int, grade: Optional[int]) -> List[Tuple[int, float]]:
        scores = self._bm25.scores(query)
        # A chunk sharing no word with the query is not a match. The notebook kept those, so
        # hybrid search gave them rank points for nothing.
        matches = [
            int(i) for i in np.argsort(-scores, kind="stable")
            if scores[i] > 0 and (not grade or self.chunks[i].grade == grade)
        ]
        return [(i, float(scores[i])) for i in matches[:n]]
