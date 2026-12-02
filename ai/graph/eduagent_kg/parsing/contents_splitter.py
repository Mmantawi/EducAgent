"""Split a book into lessons using its own table of contents.

For the Grade 4-6 books (Unit > Concept > Lesson). Headings alone are not reliable there:
every page repeats the unit and concept in its header and the lesson in its footer. Their
contents pages list every lesson with its printed page, so:

1. read the lessons from the contents pages;
2. find how far printed page numbers are from PDF page numbers;
3. start each lesson on its page, and check that "LESSON n" or its title is printed there.

Anything that doesn't agree is flagged on the section (``boundary_uncertain`` and a warning).
If the contents can't be trusted at all, a ValueError is raised instead of guessing.

Front matter, unit cover pages (stories and video prompts) and the credits at the end are left
out. So are page headers and footers, unless what MinerU labelled that way is lesson content.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from eduagent_kg.ids import make_section_id
from eduagent_kg.schemas.documents import ParsedBlock, ParsedDocument, TextbookSection
from eduagent_kg.schemas.enums import BlockType

from .splitter import OCR_ARTIFACT_RE

UNIT_LINE = re.compile(r"^Unit\s*(\d+)\s*(.*)$", re.IGNORECASE)
CONCEPT_LINE = re.compile(r"^Concept\s*(\d+)\.(\d+)\s*(.*)$", re.IGNORECASE)
LESSON_LINE = re.compile(r"^Lesson\s*(\d+)\s*(.*)$", re.IGNORECASE)
TRAILING_PAGE = re.compile(r"^(.*?)[\s.]*\b(\d{1,3})$")
# Printed in capitals only where a lesson starts; footers say "Lesson 1: Big Numbers". MinerU
# often labels it a page header, so its label is ignored.
OPENER = re.compile(r"^LESSON\s*(\d+)\b")

# Page furniture, as labelled by MinerU.
EDGE_TYPES = frozenset({"header", "footer", "page_number", "aside_text"})
# Headers and footers that really are headers and footers.
FURNITURE = re.compile(
    r"^lesson\s*\d|\bconcept\s*\d|^(unit|theme)\b|^photo credit|^math term", re.IGNORECASE
)
CREDITS = "revised and supervised by"
BOILERPLATE = re.compile(
    r"^(check your understanding"
    r"|follow your teacher['’]s instructions to complete this activity\.?"
    r"|(check your understanding\s*)?follow your teacher['’]s instructions to complete this activity\.?"
    r"|quick code(\s*egm\d+)?|egm\d+)$",
    re.IGNORECASE,
)


@dataclass
class ContentsLesson:
    unit: int
    concept: str
    number: int
    title: str
    printed_page: int | None = None
    start: int = 0  # PDF page
    warnings: list[str] = field(default_factory=list)

    @property
    def heading(self) -> str:
        return f"Lesson {self.number} {self.title}".strip()


@dataclass
class Contents:
    lessons: list[ContentsLesson]
    units: dict[int, str]  # number -> title; a title the contents lack is found later
    last_page: int  # PDF page where the contents end


def read_contents(document: ParsedDocument) -> Contents | None:
    """Read the contents pages, or return None if the book has no Unit/Concept/Lesson contents."""
    pages = _by_page(document)
    first = next((
        page for page in sorted(pages)
        if any(b.text.strip().casefold() == "table of contents" for b in pages[page])
    ), None)
    if first is None:
        return None
    lines: list[str] = []
    page = last = first
    while page in pages:
        found = [
            line.strip() for block in pages[page] if block.source_type not in EDGE_TYPES
            for line in block.text.splitlines() if line.strip()
        ]
        if sum(bool(CONCEPT_LINE.match(x) or LESSON_LINE.match(x)) for x in found) < 2:
            break
        lines += found
        last = page
        page += 1

    lessons: list[ContentsLesson] = []
    units: dict[int, str] = {}
    concept = None  # (unit, heading)
    open_entry = None  # what a wrapped line continues: ("unit", n), "concept", "lesson" or None
    previous_page = 0
    for line in lines:
        if match := UNIT_LINE.match(line):
            units[int(match[1])] = match[2].strip()
            open_entry = ("unit", int(match[1]))
        elif match := CONCEPT_LINE.match(line):
            concept = (int(match[1]), f"Concept {match[1]}.{match[2]} {match[3].strip()}".strip())
            open_entry = "concept"
        elif (match := LESSON_LINE.match(line)) and concept:
            lessons.append(ContentsLesson(concept[0], concept[1], int(match[1]), match[2].strip()))
            open_entry = "lesson"
        elif open_entry == "lesson":
            lessons[-1].title = f"{lessons[-1].title} {line}"
        elif open_entry == "concept" and not line.casefold().startswith("theme"):
            concept = (concept[0], f"{concept[1]} {line}")
            continue
        elif isinstance(open_entry, tuple) and not line.casefold().startswith("theme"):
            units[open_entry[1]] = f"{units[open_entry[1]]} {line}".strip()
            continue
        else:
            open_entry = None
            continue

        if open_entry == "lesson":
            lesson = lessons[-1]
            page_match = TRAILING_PAGE.match(lesson.title)
            # Printed pages only go up, which tells "Applications 1" (a title) from a page.
            if page_match and int(page_match[2]) > previous_page:
                lesson.title = page_match[1]
                lesson.printed_page = previous_page = int(page_match[2])
                open_entry = None
            lesson.title = lesson.title.rstrip(" .")
    return Contents(lessons, units, last) if lessons else None


class ContentsSplitter:
    def split(self, document: ParsedDocument) -> list[TextbookSection]:
        contents = read_contents(document)
        if contents is None:
            raise ValueError("This book has no Unit/Concept/Lesson table of contents")
        _check_numbering(contents.lessons)
        pages = _by_page(document)
        _find_starts(contents, pages, document.page_count)
        return self._sections(document, contents, pages)

    def _sections(
        self, document: ParsedDocument, contents: Contents, pages: dict[int, list[ParsedBlock]]
    ) -> list[TextbookSection]:
        lessons = contents.lessons
        covers: set[int] = set()
        unit_headings: dict[int, str] = {}
        for index, lesson in enumerate(lessons):
            if index and lessons[index - 1].unit == lesson.unit:
                continue
            cover = lesson.start - 1
            title = _cover_title(pages.get(cover, []), lesson.unit)
            if title is not None:
                covers.add(cover)
            name = contents.units.get(lesson.unit) or title or ""
            unit_headings[lesson.unit] = f"Unit {lesson.unit} {name}".strip()

        book_end = next((
            page for page in sorted(pages) if page > lessons[-1].start
            and any(CREDITS in block.text.casefold() for block in pages[page])
        ), document.page_count + 1)
        is_content = _content_filter(document, lessons)
        sections: list[TextbookSection] = []
        occurrences: Counter[tuple[str, ...]] = Counter()
        for index, lesson in enumerate(lessons):
            end = lessons[index + 1].start if index + 1 < len(lessons) else book_end
            blocks = [
                block for page in range(lesson.start, end) if page not in covers
                for block in pages.get(page, []) if is_content(block)
            ]
            path = [unit_headings[lesson.unit], lesson.concept, lesson.heading]
            occurrences[tuple(path)] += 1
            content = _without_opener(blocks, lesson)
            text = "\n".join(filter(None, [lesson.heading, *map(_clean, content)]))
            sections.append(TextbookSection(
                section_id=make_section_id(
                    document.document_id, path, occurrences[tuple(path)]
                ),
                document_id=document.document_id, book_id=document.book_id,
                heading=lesson.heading, heading_path=path,
                page_start=lesson.start,
                page_end=max((block.page_end for block in blocks), default=lesson.start),
                text=text,
                block_ids=[block.block_id for block in blocks],
                table_block_ids=[b.block_id for b in blocks if b.block_type == BlockType.TABLE],
                image_block_ids=[b.block_id for b in blocks if b.block_type == BlockType.IMAGE],
                boundary_uncertain=bool(lesson.warnings), warnings=lesson.warnings,
                grade=document.grade, subject=document.subject,
                original_language=document.original_language,
            ))
        return sections


def _by_page(document: ParsedDocument) -> dict[int, list[ParsedBlock]]:
    pages: dict[int, list[ParsedBlock]] = defaultdict(list)
    for block in sorted(document.blocks, key=lambda item: item.order):
        pages[block.page_start].append(block)
    return pages


def _content_filter(document: ParsedDocument, lessons: list[ContentsLesson]):
    """Decide which blocks to keep. MinerU sometimes labels real content near a page edge as a
    header or footer, e.g. a data set or an activity. Unlike real ones, it appears on only one
    page and isn't a title, and it says something.
    """
    pages_with: dict[str, set[int]] = defaultdict(set)
    for block in document.blocks:
        pages_with[_letters(block.text)].add(block.page_start)
    titles = {_letters(lesson.title) for lesson in lessons}
    titles |= {_letters(re.sub(r"^Concept\s*[\d.]+", "", lesson.concept)) for lesson in lessons}

    def is_content(block: ParsedBlock) -> bool:
        if block.source_type not in EDGE_TYPES:
            return True
        if block.source_type not in {"header", "footer"}:
            return False
        text = block.text.strip()
        says_something = (
            len(re.findall(r"[A-Za-z]{3,}", text)) >= 3 or len(re.findall(r"\d+", text)) >= 4
        )
        return (
            says_something and not OPENER.match(text) and not FURNITURE.search(text)
            and _letters(text) not in titles and len(pages_with[_letters(text)]) == 1
        )

    return is_content


def _check_numbering(lessons: list[ContentsLesson]) -> None:
    """Lessons are numbered 1, 2, 3... within a unit, so a gap means the contents were misread."""
    expected: Counter[int] = Counter()
    for lesson in lessons:
        expected[lesson.unit] += 1
        if lesson.number != expected[lesson.unit]:
            raise ValueError(
                f"Contents pages were misread: unit {lesson.unit} should list lesson "
                f"{expected[lesson.unit]} next, but lists '{lesson.heading}'"
            )
    units = list(dict.fromkeys(lesson.unit for lesson in lessons))
    if units != list(range(1, len(units) + 1)):
        raise ValueError(f"Contents pages were misread: found units {units}")


def _find_starts(
    contents: Contents, pages: dict[int, list[ParsedBlock]], page_count: int
) -> None:
    lessons = contents.lessons
    openers: dict[int, int] = {}  # PDF page -> lesson number printed on it
    for page in sorted(pages):
        if page <= contents.last_page:
            continue
        for block in pages[page]:
            match = OPENER.match(block.text.strip())
            if match:
                openers[page] = int(match[1])
                break

    offsets = Counter(
        page - lesson.printed_page for lesson in lessons if lesson.printed_page is not None
        for page, number in openers.items() if number == lesson.number
    )
    numbered = sum(lesson.printed_page is not None for lesson in lessons)
    offset, agreeing = offsets.most_common(1)[0] if offsets else (0, 0)
    if agreeing * 2 < numbered or not numbered:
        raise ValueError(
            "Can't match the contents to the pages: 'LESSON n' is on the listed page for only "
            f"{agreeing} of {numbered} lessons"
        )

    expected = [
        lesson.printed_page + offset if lesson.printed_page is not None else None
        for lesson in lessons
    ]
    previous = contents.last_page
    for index, lesson in enumerate(lessons):
        listed = expected[index]
        if listed is not None and (
            openers.get(listed) == lesson.number
            # Where OCR missed "LESSON n", the title on the page is just as good.
            or listed not in openers
            and any(_same_title(block.text, lesson.title) for block in pages.get(listed, []))
        ):
            lesson.start = listed
        else:
            limit = next((p for p in expected[index + 1:] if p is not None), page_count + 1)
            found = [
                page for page, number in openers.items()
                if previous < page < limit and number == lesson.number
            ]
            if len(found) == 1:
                lesson.start = found[0]
                if listed is not None:
                    lesson.warnings.append(
                        f"The contents list PDF page {listed}, but 'LESSON {lesson.number}' is on "
                        f"page {found[0]}; started there."
                    )
            elif listed is not None:
                lesson.start = listed
                lesson.warnings.append(
                    f"'LESSON {lesson.number}' wasn't found on PDF page {listed}; the start comes "
                    "from the contents alone."
                )
            else:
                raise ValueError(f"Can't find where unit {lesson.unit} '{lesson.heading}' starts")
        if not previous < lesson.start <= page_count:
            raise ValueError(
                f"Unit {lesson.unit} '{lesson.heading}' would start on PDF page {lesson.start}, "
                f"which isn't after the previous lesson ({previous}) and within the book"
            )
        previous = lesson.start


def _cover_title(blocks: list[ParsedBlock], unit: int) -> str | None:
    """The unit title printed on a unit's cover page, or None if this isn't that cover.

    Lesson pages name their unit too, but only in the page header.
    """
    body = [
        line.strip() for b in blocks if b.source_type not in EDGE_TYPES
        for line in b.text.splitlines()
    ]
    for text in body:
        match = re.search(rf"\bUnit\s*{unit}\b[\s:]*(.*)$", text, re.IGNORECASE)
        if match:
            return " ".join(match[1].split())
    if any(re.match(r"unit (opener )?video", text, re.IGNORECASE) for text in body):
        return ""
    return None


def _without_opener(blocks: list[ParsedBlock], lesson: ContentsLesson) -> list[str]:
    """Block texts without "LESSON n" and the title, which is added back as the first line.

    On the lesson's first page, the title is in the same block as "LESSON n" or in one of its
    own ("LESSON n" itself may already be gone, as a page header).
    """
    texts = [block.text for block in blocks]
    for index, block in enumerate(blocks):
        if block.page_start != lesson.start:
            break
        text = block.text.strip()
        match = OPENER.match(text)
        if match and int(match[1]) == lesson.number:
            text = texts[index] = text[match.end():].strip()
        if _same_title(text, lesson.title):
            texts[index] = ""
            break
    return texts


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def _same_title(text: str, title: str) -> bool:
    return bool(_letters(text)) and _letters(text) == _letters(title)


def _clean(text: str) -> str:
    # Not splitter.clean_text: it drops short rows of numbers, which are data sets here.
    lines = (OCR_ARTIFACT_RE.sub("", line).rstrip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line.strip() and not BOILERPLATE.match(line.strip()))
