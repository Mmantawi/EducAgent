"""Build and open the Chroma index."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

from ai.rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_sections, load_sections

# Under /data, which git ignores. The tracked chroma_db/ holds the old page-based index.
DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "rag" / "chroma"
DEFAULT_COLLECTION = "curriculum_sections"
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH = 500

Embedder = Callable[[Sequence[str]], List[List[float]]]


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: Sequence[str]) -> List[List[float]]:
    """Default embedder. Queries must use the same one the index was built with."""
    return _model().encode(list(texts), normalize_embeddings=True).tolist()


def build_index(
    textbooks: Iterable[Path], db_path: Path = DEFAULT_DB, *,
    collection: str = DEFAULT_COLLECTION, size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP, embed: Embedder = embed_texts,
) -> int:
    """Replace ``collection`` with the chunks of every given textbook.json; returns the count."""
    chunks = [
        chunk for path in textbooks for chunk in chunk_sections(load_sections(path), size, overlap)
    ]
    if not chunks:
        raise ValueError("the textbooks contain no text to index")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("duplicate section_id: was the same textbook passed twice?")
    # Embed before touching the database, so a failure here keeps the old index.
    vectors = embed([chunk.indexed_text for chunk in chunks])

    client = _client(db_path)
    if collection in _collection_names(client):
        client.delete_collection(collection)
    target = client.create_collection(
        collection, embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        target.add(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=vectors[start:start + BATCH],
            documents=[chunk.text for chunk in batch],
            metadatas=[_metadata(chunk) for chunk in batch],
        )
    return len(chunks)


def open_index(db_path: Path = DEFAULT_DB, collection: str = DEFAULT_COLLECTION):
    """Return the Chroma collection, or raise FileNotFoundError if it was never built."""
    if Path(db_path).is_dir():
        client = _client(db_path)
        if collection in _collection_names(client):
            return client.get_collection(collection, embedding_function=None)
    raise FileNotFoundError(
        f"No index '{collection}' in {db_path}. Build it: python -m ai.rag.cli build <textbook.json>"
    )


def load_chunks(collection) -> List[Chunk]:
    """Read every chunk back from the index, so searching doesn't need textbook.json."""
    stored = collection.get(include=["documents", "metadatas"])
    return [
        Chunk(
            chunk_id=chunk_id, text=text, section_id=meta["section_id"], source=meta["source"],
            grade=meta["grade"], heading_path=tuple(meta["heading_path"].split("\n")),
            page_start=meta["page_start"], page_end=meta["page_end"],
            section_text=meta["section_text"],
        )
        for chunk_id, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])
    ]


def _metadata(chunk: Chunk) -> Dict[str, object]:
    return {
        "section_id": chunk.section_id, "source": chunk.source, "grade": chunk.grade,
        "heading_path": "\n".join(chunk.heading_path),  # Chroma metadata must be flat
        "page_start": chunk.page_start, "page_end": chunk.page_end,
        "section_text": chunk.section_text,
    }


def _client(db_path: Path):
    import chromadb

    return chromadb.PersistentClient(path=str(db_path))


def _collection_names(client) -> List[str]:
    # Chroma versions return either names or Collection objects here.
    return [getattr(item, "name", item) for item in client.list_collections()]
