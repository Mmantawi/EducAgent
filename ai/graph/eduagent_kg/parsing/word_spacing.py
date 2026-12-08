"""Put back spaces that MinerU's OCR lost ("themedian" -> "the median").

It happens mostly around highlighted words, which are the key vocabulary. Guessing from a
dictionary could break real words, so a second OCR of the same pages has to confirm each
split. Only spaces are added: letters never change. A word is split only if:

- the second OCR has exactly those words next to each other on the same page;
- the second OCR never has the joined word anywhere in the book;
- the joined word isn't on several pages, which would suggest it's a real word.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from eduagent_kg.schemas.documents import ParsedDocument
from eduagent_kg.schemas.enums import BlockType

MAX_PARTS = 4
MIN_LETTERS = 5
# A joined word on this many pages is taken to be a real one.
REAL_WORD_PAGES = 4
# Letters only, outside HTML tags and LaTeX commands.
SKIP_OR_WORD = re.compile(r"<[^>]*>|\\[A-Za-z]+|(?P<word>[A-Za-z]+)")


@dataclass(frozen=True)
class SpacingFix:
    page: int
    before: str
    after: str


def restore_spaces(
    document: ParsedDocument, reference_pages: dict[int, str]
) -> tuple[ParsedDocument, list[SpacingFix]]:
    """Return the document with lost spaces restored, and every change made.

    ``reference_pages`` is another OCR of the same PDF: PDF page number -> text.
    """
    known: set[str] = set()
    joined: dict[int, dict[str, set[tuple[int, ...]]]] = {}
    for page, text in reference_pages.items():
        words = [word.lower() for word in re.findall(r"[A-Za-z]+", text)]
        known.update(words)
        # What the page's neighbouring words look like with no spaces -> the lengths of the words.
        on_page: dict[str, set[tuple[int, ...]]] = defaultdict(set)
        for start in range(len(words)):
            for count in range(2, MAX_PARTS + 1):
                parts = words[start:start + count]
                if len(parts) == count:
                    on_page["".join(parts)].add(tuple(len(part) for part in parts))
        joined[page] = on_page

    pages_with: Counter[str] = Counter()
    seen: set[tuple[str, int]] = set()
    for block in document.blocks:
        for match in SKIP_OR_WORD.finditer(block.text):
            if match["word"] and (match["word"].lower(), block.page_start) not in seen:
                seen.add((match["word"].lower(), block.page_start))
                pages_with[match["word"].lower()] += 1

    fixes: list[SpacingFix] = []

    def fix_block(block):
        on_page = joined.get(block.page_start, {})

        def replace(match: re.Match) -> str:
            word = match["word"]
            if word is None:
                return match[0]
            key = word.lower()
            splits = on_page.get(key, set())
            if (
                len(word) < MIN_LETTERS or len(splits) != 1 or key in known
                or pages_with[key] >= REAL_WORD_PAGES
            ):
                return word
            parts, position = [], 0
            for length in next(iter(splits)):
                parts.append(word[position:position + length])
                position += length
            after = " ".join(parts)
            fixes.append(SpacingFix(block.page_start, word, after))
            return after

        if block.block_type == BlockType.EQUATION:
            return block
        text = SKIP_OR_WORD.sub(replace, block.text)
        return block if text == block.text else block.model_copy(update={"text": text})

    blocks = [fix_block(block) for block in document.blocks]
    return document.model_copy(update={"blocks": blocks}), fixes
