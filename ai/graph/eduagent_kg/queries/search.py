"""Lexical ranking for finding learning nodes from free text ("subtract with regrouping")."""

import re

from eduagent_kg.resolution.normalization import normalize_text

STOPWORDS = frozenset(
    "a an and are by do does for from how i in is it of on or the to what when with you".split()
)
_SUFFIX = re.compile(r"(ing|ion|ions|ed|es|s)$")


def _stem(token: str) -> str:
    # Crude, but lets "subtracting"/"subtraction"/"subtract" meet; only applied to longer words.
    return _SUFFIX.sub("", token) if len(token) > 4 else token


def _tokens(text: str) -> set[str]:
    return {_stem(t) for t in normalize_text(text).split() if t not in STOPWORDS}


def match_score(query: str, name: str, aliases: list[str], description: str | None) -> float:
    """0 means no match. Exact name > name contains query > word overlap (name words weigh double)."""
    needle = normalize_text(query)
    labels = [normalize_text(value) for value in [name, *aliases] if value]
    if needle in labels:
        return 100.0
    if needle and any(needle in label for label in labels):
        return 50.0
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    label_tokens = set().union(*(_tokens(label) for label in labels))
    description_tokens = _tokens(description or "")
    name_hits = len(query_tokens & label_tokens)
    description_hits = len(query_tokens & description_tokens - label_tokens)
    if not name_hits and description_hits < 2:
        return 0.0
    return 40.0 * (2 * name_hits + description_hits) / (2 * len(query_tokens))


def rank(query: str, candidates, limit: int, key):
    """Return up to ``limit`` candidates ordered by score; ``key`` maps a candidate to
    (name, aliases, description)."""
    scored = [(match_score(query, *key(item)), item) for item in candidates]
    scored = [(score, item) for score, item in scored if score > 0]
    # On a tie, prefer the shorter name: "Remainder" before "Find a remainder".
    scored.sort(key=lambda pair: (
        -pair[0], len(key(pair[1])[0].split()), key(pair[1])[0],
    ))
    return [item for _, item in scored[:limit]]
