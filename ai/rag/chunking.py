"""Cut the lesson sections in textbook.json into chunks small enough to embed.

The graph is extracted from the same sections, so ``section_id`` links a chunk to its graph
nodes. This module only relies on the textbook.json format, not on the graph package.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

DEFAULT_SIZE = 100
DEFAULT_OVERLAP = 20


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    section_id: str
    source: str  # the textbook's document_id
    grade: int
    heading_path: Tuple[str, ...]
    page_start: int  # the section's page range: textbook.json has no page per line
    page_end: int
    text: str
    section_text: str  # the whole lesson section, given to the tutor

    @property
    def indexed_text(self) -> str:
        """What gets searched: the chapter and lesson titles, then the chunk."""
        return " > ".join(self.heading_path) + "\n" + self.text


def load_sections(textbook_path: Path) -> List[Dict[str, Any]]:
    return json.loads(Path(textbook_path).read_text(encoding="utf-8"))["sections"]


def split_text(text: str, size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Split at line breaks into pieces of at most ``size`` words.

    The next piece repeats whole lines from the end of the previous one, up to ``overlap``
    words. A single line longer than ``size`` is cut into overlapping word windows.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    lines: List[List[str]] = []
    for line in text.splitlines():
        words = line.split()
        while len(words) > size:
            lines.append(words[:size])
            words = words[size - overlap:]
        if words:
            lines.append(words)

    pieces: List[str] = []
    current: List[List[str]] = []
    for line in lines:
        if current and _count(current) + len(line) > size:
            pieces.append(_join(current))
            current = _tail(current, min(overlap, size - len(line)))
        current.append(line)
    if current:
        pieces.append(_join(current))
    return pieces


def chunk_sections(
    sections: Iterable[Dict[str, Any]], size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP
) -> List[Chunk]:
    chunks: List[Chunk] = []
    for section in sections:
        # Titles are added back through heading_path. A section with nothing else (a chapter
        # title page) has no content to retrieve and gets no chunks.
        titles = {title.strip() for title in section["heading_path"]}
        body = "\n".join(
            line for line in section["text"].splitlines() if line.strip() not in titles
        )
        for number, piece in enumerate(split_text(body, size, overlap)):
            chunks.append(Chunk(
                chunk_id=f"{section['section_id']}#{number}", section_id=section["section_id"],
                source=section["document_id"], grade=section["grade"],
                heading_path=tuple(section["heading_path"]),
                page_start=section["page_start"], page_end=section["page_end"],
                text=piece, section_text=section["text"],
            ))
    return chunks


def _count(lines: List[List[str]]) -> int:
    return sum(len(line) for line in lines)


def _join(lines: List[List[str]]) -> str:
    return "\n".join(" ".join(line) for line in lines)


def _tail(lines: List[List[str]], limit: int) -> List[List[str]]:
    kept: List[List[str]] = []
    for line in reversed(lines):
        if _count(kept) + len(line) > limit:
            break
        kept.insert(0, line)
    return kept
