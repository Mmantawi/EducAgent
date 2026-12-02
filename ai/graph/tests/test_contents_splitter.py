import unittest

from eduagent_kg.parsing.contents_splitter import ContentsSplitter, read_contents
from eduagent_kg.parsing.mineru import MinerUParser, _collect_text
from eduagent_kg.parsing.split import split_sections
from eduagent_kg.parsing.splitter import HierarchicalSectionSplitter
from eduagent_kg.schemas.documents import ParsedBlock, ParsedDocument
from eduagent_kg.schemas.enums import BlockType

from test_splitter import BOOK as GRADE_3_BOOK
from test_splitter import _document as grade_3_document

CONTENTS = [
    (1, "paragraph_title", "Table of Contents"),
    # As MinerU reads Grade 4: the "Unit 1" line is missing, one title is wrapped, one title
    # ends in a number, and (as in Grade 6) the first page number is missing.
    (1, "index", "Foreword viii\nTheme 1 | Number Sense\nConcept 1.1 Place Value\n"
                 "Lesson 1 Big Numbers\nLesson 2Changing Place\nValues and Digits. 4\n"
                 "Unit 2 Data\nand Graphs\nConcept 2.1 Reading Data\n"
                 "Lesson 1 Applications 1 8\nLesson 2 Applications 2 ..9"),
    (1, "page_number", "iii"),
]
# Printed page = PDF page - 1 (lesson 1 is on printed page 3, PDF page 4).
BODY = [
    (2, "text", "Dear Parent/Guardian"),
    (3, "doc_title", "Theme 1 Number Sense Unit 1 Place Value and Numbers"),
    (3, "text", "Omar is a myrmecologist."),
    (4, "header", "UNIT 1 CONCEPT 1 Place Value"),
    (4, "paragraph_title", "LESSON 1 Big Numbers"),
    (4, "text", "A milliard is a big number."),
    (4, "paragraph_title", "Check Your Understanding"),
    (4, "text", "Follow your teacher's instructions to complete this activity."),
    (4, "footer", "Lesson 1: Big Numbers"),
    (4, "page_number", "3"),
    (5, "text", "LESSON 2"),
    (5, "doc_title", "Changing Place Values and Digits"),
    (5, "text", "Each place is ten times bigger."),
    (6, "header", "CONCEPT 1 Place Value"),
    (6, "text", "Lesson 2 continues here."),
    (6, "footer", "Lesson 2: Changing Place Values and Digits"),
    (8, "text", "Unit Opener Video: Data"),
    (9, "paragraph_title", "LESSON 1 Applications 1"),
    (9, "text", "2 3 5 7 8 9 12"),
    (9, "text", "42"),
    (10, "paragraph_title", "LESSON 2 Applications 2"),
    (10, "table", "<table><tr><td>Score</td></tr></table>"),
]
CREDITS = [
    (11, "header", "Revised and Supervised by"),
    (11, "text", "A Person"),
    (12, "text", "Primary 4 Student Book"),
]


def _document(rows, page_count=None):
    types = {"table": BlockType.TABLE, "paragraph_title": BlockType.HEADING}
    return ParsedDocument(
        document_id="doc", book_id="book", title="Test", source_uri="x", content_hash="0" * 64,
        page_count=page_count or max(page for page, _, _ in rows), parser_name="test",
        parser_version="1", grade=4, subject="mathematics", original_language="en",
        blocks=[
            ParsedBlock(block_id=f"b{i}", block_type=types.get(kind, BlockType.PARAGRAPH),
                        source_type=kind, text=text, page_start=page, page_end=page, order=i)
            for i, (page, kind, text) in enumerate(rows)
        ],
    )


def _without(text):
    return [row for row in BODY if not row[2].startswith(text)]


class ContentsTest(unittest.TestCase):
    def test_reads_lessons_wrapped_titles_and_pages(self):
        contents = read_contents(_document(CONTENTS + BODY))
        self.assertEqual(
            [(x.unit, x.heading, x.printed_page) for x in contents.lessons],
            [(1, "Lesson 1 Big Numbers", None),
             (1, "Lesson 2 Changing Place Values and Digits", 4),
             (2, "Lesson 1 Applications 1", 8), (2, "Lesson 2 Applications 2", 9)],
        )
        self.assertEqual(contents.units, {2: "Data and Graphs"})
        self.assertEqual(contents.last_page, 1)

    def test_a_missed_lesson_is_an_error(self):
        rows = [(p, k, t.replace("Lesson 1 Big Numbers\n", "")) for p, k, t in CONTENTS]
        with self.assertRaisesRegex(ValueError, "misread"):
            ContentsSplitter().split(_document(rows + BODY))


class ContentsSplitterTest(unittest.TestCase):
    def setUp(self):
        self.sections = ContentsSplitter().split(_document(CONTENTS + BODY))

    def test_one_section_per_lesson_with_its_unit_and_concept(self):
        self.assertEqual([s.heading_path for s in self.sections], [
            ["Unit 1 Place Value and Numbers", "Concept 1.1 Place Value", "Lesson 1 Big Numbers"],
            ["Unit 1 Place Value and Numbers", "Concept 1.1 Place Value",
             "Lesson 2 Changing Place Values and Digits"],
            ["Unit 2 Data and Graphs", "Concept 2.1 Reading Data", "Lesson 1 Applications 1"],
            ["Unit 2 Data and Graphs", "Concept 2.1 Reading Data", "Lesson 2 Applications 2"],
        ])
        self.assertEqual([(s.page_start, s.page_end) for s in self.sections],
                         [(4, 4), (5, 6), (9, 9), (10, 10)])
        self.assertFalse(any(s.warnings or s.boundary_uncertain for s in self.sections))
        self.assertEqual(len({s.section_id for s in self.sections}), 4)

    def test_page_furniture_boilerplate_and_the_repeated_title_are_removed(self):
        self.assertEqual(self.sections[0].text, "Lesson 1 Big Numbers\nA milliard is a big number.")
        self.assertEqual(
            self.sections[1].text,
            "Lesson 2 Changing Place Values and Digits\nEach place is ten times bigger.\n"
            "Lesson 2 continues here.",
        )

    def test_front_matter_and_unit_covers_are_left_out(self):
        text = "\n".join(s.text for s in self.sections)
        for unwanted in ("Dear Parent", "myrmecologist", "Unit Opener Video"):
            self.assertNotIn(unwanted, text)

    def test_number_only_lines_are_kept_because_they_are_data(self):
        self.assertIn("2 3 5 7 8 9 12\n42", self.sections[2].text)
        self.assertEqual(len(self.sections[3].table_block_ids), 1)

    def test_a_start_with_no_heading_on_its_page_is_flagged(self):
        sections = ContentsSplitter().split(_document(CONTENTS + _without("LESSON 2 Applications")))
        self.assertEqual([s.page_start for s in sections], [4, 5, 9, 10])
        self.assertEqual([s.boundary_uncertain for s in sections], [False, False, False, True])

    def test_a_heading_on_another_page_wins_and_is_flagged(self):
        rows = [(11, k, t) if t.startswith(("LESSON 2 Applications", "<table")) else (p, k, t)
                for p, k, t in BODY]
        sections = ContentsSplitter().split(_document(CONTENTS + rows))
        self.assertEqual(sections[3].page_start, 11)
        self.assertIn("page 11", sections[3].warnings[0])

    def test_contents_that_do_not_match_the_pages_are_an_error(self):
        rows = [row for row in BODY if not row[2].startswith("LESSON")]
        with self.assertRaisesRegex(ValueError, "Can't match"):
            ContentsSplitter().split(_document(CONTENTS + rows))


    def test_a_start_labelled_as_a_header_counts(self):
        rows = [(p, "header" if t.startswith("LESSON") else k, t) for p, k, t in BODY]
        sections = ContentsSplitter().split(_document(CONTENTS + rows))
        self.assertEqual([s.page_start for s in sections], [4, 5, 9, 10])
        self.assertFalse(any(s.warnings for s in sections))
        # The title appears once, even though "LESSON n" was dropped as a header.
        self.assertEqual(
            sections[1].text.splitlines()[:2],
            ["Lesson 2 Changing Place Values and Digits", "Each place is ten times bigger."],
        )

    def test_the_title_confirms_a_start_when_lesson_n_was_missed(self):
        rows = [row for row in BODY if row[2] != "LESSON 2"]
        sections = ContentsSplitter().split(_document(CONTENTS + rows))
        self.assertEqual(sections[1].page_start, 5)
        self.assertFalse(sections[1].warnings)

    def test_content_labelled_as_a_header_or_footer_is_kept(self):
        kept = ["7,3,8,7,9,8,2,4", "1. Draw an array with your digit cards.", "Part B: Box Plots"]
        dropped = ["Reading Data", "Applications 1", "EXI. EWEBC", "CONCEPT 1 Reading Some Data"]
        rows = BODY + [(9, "footer", text) for text in kept + dropped]
        rows += [(page, "header", "Measures of Central Tendency") for page in (9, 10)]
        rows += [(9, "aside_text", "Photo Credit: someone took this picture")]
        text = ContentsSplitter().split(_document(CONTENTS + rows))[2].text.splitlines()
        for line in kept:
            self.assertIn(line, text)
        for line in [*dropped, "Measures of Central Tendency"]:
            self.assertNotIn(line, text)
        self.assertNotIn("Photo Credit", " ".join(text))

    def test_credits_and_back_cover_are_not_part_of_the_last_lesson(self):
        last = ContentsSplitter().split(_document(CONTENTS + BODY + CREDITS))[-1]
        self.assertEqual(last.page_end, 10)
        self.assertNotIn("A Person", last.text)

    def test_a_cover_named_only_inside_an_image_is_left_out(self):
        rows = [(8, "image", "\nData\nUnit Opener Video: Data") if page == 8 else (page, kind, text)
                for page, kind, text in BODY]
        sections = ContentsSplitter().split(_document(CONTENTS + rows))
        self.assertNotIn("Opener Video", " ".join(s.text for s in sections))


class ChooseSplitterTest(unittest.TestCase):
    def test_grade_4_to_6_layout_uses_the_contents(self):
        document = _document(CONTENTS + BODY)
        self.assertEqual(split_sections(document), ContentsSplitter().split(document))

    def test_grade_3_layout_still_uses_its_headings(self):
        document = grade_3_document(GRADE_3_BOOK)
        self.assertEqual(split_sections(document), HierarchicalSectionSplitter().split(document))


class MinerUTextTest(unittest.TestCase):
    def test_nested_lines_are_kept(self):
        def line(*pieces):
            return {"type": "text", "content": [{"type": "text", "content": p} for p in pieces]}

        self.assertEqual(_collect_text([line("Lesson 1 ", "Big Numbers"), line("Lesson 2")]),
                         "Lesson 1 Big Numbers\nLesson 2")
        self.assertEqual(_collect_text([{"type": "text", "content": "a"}, {"content": "b"}]), "ab")

    def test_saved_output_keeps_labels_and_needs_no_mineru(self):
        document = MinerUParser(executable="not-installed")._convert({
            "schema": "docvortex.middle", "schema_version": "2.0",
            "metadata": {"producer": {"name": "mineru", "version": "4.1.7"}},
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "footer", "index": 0, "content": [{"type": "text", "content": "Lesson 1"}]},
            ]}],
        }, pdf_path="x.pdf", document_id="d", book_id="b", title="t", content_hash="0" * 64,
            grade=4, subject="mathematics", original_language="en")
        self.assertEqual(document.parser_version, "4.1.7")
        self.assertEqual((document.blocks[0].source_type, document.blocks[0].text),
                         ("footer", "Lesson 1"))


if __name__ == "__main__":
    unittest.main()
