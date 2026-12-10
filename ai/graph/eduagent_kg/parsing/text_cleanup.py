"""OCR noise that every later step (graph, question bank, RAG) should never see."""

import re

# OCR sometimes leaves hundreds of one character in a row (752 x "兩" in Grade 5 Lesson 10).
# Shown to a model, a run like that makes it repeat itself until its answer is cut off.
# Letters and digits only: dot leaders and long blanks ("......", "____") are layout.
REPEATED_CHARACTER_RE = re.compile(r"([^\W_])\1{19,}")


def shorten_repeated_characters(text: str) -> str:
    """Shorten runs of 20 or more of the same letter or digit to three."""
    return REPEATED_CHARACTER_RE.sub(lambda m: m.group(1) * 3, text)
