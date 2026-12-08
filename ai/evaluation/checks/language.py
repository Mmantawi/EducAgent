"""Check that the reply is in the student's language and short enough to read.

Language: counts Arabic and Latin letters, ignoring digits and symbols, so a variable
such as "p" or a unit such as "cm" in an Arabic reply is fine.

Formal Arabic: an Arabic reply should be Egyptian Arabic. Some formal (MSA) words have
a different everyday Egyptian word, for example يجب (Egyptian لازم), لماذا (ليه) or
سوف (هـ). A strong marker fails the reply on its own. A weak marker can appear in
Egyptian speech too, so the reply fails only when two different weak markers appear.
Known limit: a reply that quotes formal book text is flagged as well.

Length: a rough stand-in for reading level. Primary students lose track of very long
sentences. The limits are starting points to tune on the dev cases, not research
findings.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from ai.evaluation.checks import Finding
from ai.evaluation.contract import Check, JudgeInput, Language
from ai.evaluation.normalize import normalize_text

MAX_WORDS_PER_SENTENCE = 25
MAX_WORDS = 70
# Below this share of letters in the student's script, the reply is in the wrong language.
MIN_SHARE_IN_LANGUAGE = 0.5

_ARABIC_LETTER = re.compile(r"[ء-ي]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_SENTENCE_END = re.compile(r"[.!?؟\n]+")

# Formal words with a common Egyptian replacement (Egyptian in the comment).
_STRONG_FORMAL = (
    "يجب",      # لازم
    "ينبغي",    # المفروض
    "يتعين",    # لازم
    "لماذا",    # ليه
    "ماذا",     # إيه
    "سوف",      # هـ
    "هيا بنا",  # يلا
    "دعنا",     # خلينا
    "لديك",     # عندك
    "عليك أن",  # لازم
    "تريد",     # عايز
    "تريدين",   # عايزة
    "تريدون",   # عايزين
    "أريد",     # عايز
    "نريد",     # عايزين
    "يريد",     # عايز
)
# Formal words that Egyptian speech also uses sometimes.
_WEAK_FORMAL = (
    "هذا",   # ده
    "هذه",   # دي
    "كيف",   # إزاي
    "أين",   # فين
    "متى",   # إمتى
    "ليس",   # مش
    "لن",    # مش هـ
    "الآن",  # دلوقتي
    "الذي",  # اللي
    "التي",  # اللي
    "هل",    # (none: Egyptian asks "تحب؟" without it)
)


def _marker_pattern(marker: str) -> "re.Pattern[str]":
    # Allow the joined prefixes و and ف, as in فيجب or وهذا.
    return re.compile(rf"(?<!\w)[وف]?{re.escape(normalize_text(marker))}(?!\w)")


_STRONG_PATTERNS = tuple((marker, _marker_pattern(marker)) for marker in _STRONG_FORMAL)
_WEAK_PATTERNS = tuple((marker, _marker_pattern(marker)) for marker in _WEAK_FORMAL)


def formal_markers(text: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Formal Arabic markers found in text, as (strong, weak)."""
    normalized = normalize_text(text)
    strong = tuple(marker for marker, pattern in _STRONG_PATTERNS if pattern.search(normalized))
    weak = tuple(marker for marker, pattern in _WEAK_PATTERNS if pattern.search(normalized))
    return strong, weak


def check_language(judge_input: JudgeInput) -> Optional[Finding]:
    reply = judge_input.tutor_reply
    arabic = len(_ARABIC_LETTER.findall(reply))
    latin = len(_LATIN_LETTER.findall(reply))
    if arabic + latin == 0:
        return None
    wanted = arabic if judge_input.language is Language.EGYPTIAN_ARABIC else latin
    share = wanted / (arabic + latin)
    if share < MIN_SHARE_IN_LANGUAGE:
        name = "Arabic" if judge_input.language is Language.EGYPTIAN_ARABIC else "English"
        return Finding(Check.LANGUAGE, f"Only {share:.0%} of the letters are {name}, the student's language.")
    if judge_input.language is Language.EGYPTIAN_ARABIC:
        strong, weak = formal_markers(reply)
        if strong or len(weak) >= 2:
            found = ", ".join(strong + weak)
            return Finding(Check.LANGUAGE, f"The reply uses formal Arabic ({found}), not Egyptian Arabic.")
    return None


def check_length(judge_input: JudgeInput) -> Optional[Finding]:
    reply = judge_input.tutor_reply
    # Decimal points are not sentence ends.
    sentences = _SENTENCE_END.split(re.sub(r"(?<=\d)\.(?=\d)", "", reply))
    longest = max((len(sentence.split()) for sentence in sentences), default=0)
    total = len(reply.split())
    if longest > MAX_WORDS_PER_SENTENCE:
        return Finding(Check.READING_LEVEL, f"A sentence has {longest} words; the limit is {MAX_WORDS_PER_SENTENCE}.")
    if total > MAX_WORDS:
        return Finding(Check.READING_LEVEL, f"The reply has {total} words; the limit is {MAX_WORDS}.")
    return None
