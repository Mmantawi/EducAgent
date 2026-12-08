import unittest

from eduagent_kg.parsing.word_spacing import REAL_WORD_PAGES, SpacingFix, restore_spaces
from eduagent_kg.schemas.enums import BlockType

from test_contents_splitter import _document


def _fix(rows, reference):
    document, fixes = restore_spaces(_document(rows), reference)
    return [block.text for block in document.blocks], fixes


class RestoreSpacesTest(unittest.TestCase):
    def test_restores_spaces_the_other_ocr_confirms_and_keeps_the_case(self):
        texts, fixes = _fix(
            [(1, "text", "I can find themedianand use OneMilliard.")],
            {1: "I can find the median and use One Milliard place."},
        )
        self.assertEqual(texts, ["I can find the median and use One Milliard."])
        self.assertEqual(fixes, [SpacingFix(1, "themedianand", "the median and"),
                                 SpacingFix(1, "OneMilliard", "One Milliard")])

    def test_needs_the_words_side_by_side_on_the_same_page(self):
        for reference in (
            {1: "nothing useful", 2: "the median"},    # on another page
            {1: "median the"},                         # in another order
            {1: "the big median"},                     # not side by side
            {},                                        # no second OCR for this page
        ):
            with self.subTest(reference=reference):
                texts, fixes = _fix([(1, "text", "themedian")], reference)
                self.assertEqual((texts, fixes), (["themedian"], []))

    def test_real_words_are_left_alone(self):
        # The other OCR has the joined word somewhere in the book.
        self.assertEqual(_fix([(1, "text", "anthill")], {1: "ant hill", 2: "anthill"})[1], [])
        # MinerU reads it as one word on several pages.
        rows = [(page, "text", "anthill") for page in range(1, REAL_WORD_PAGES + 1)]
        reference = {page: "ant hill" for page in range(1, REAL_WORD_PAGES + 1)}
        self.assertEqual(_fix(rows, reference)[1], [])
        self.assertEqual(len(_fix(rows[:-1], reference)[1]), REAL_WORD_PAGES - 1)

    def test_short_and_ambiguous_words_are_left_alone(self):
        self.assertEqual(_fix([(1, "text", "into")], {1: "in to"})[1], [])
        self.assertEqual(_fix([(1, "text", "nowhere")], {1: "now here and no where"})[1], [])

    def test_html_tags_latex_and_equations_are_not_touched(self):
        reference = {1: "col span and times two and the mean"}
        rows = [
            (1, "table", "<td colspan=2>themean</td>"),
            (1, "text", r"3 \timestwo 4"),
        ]
        self.assertEqual(_fix(rows, reference)[0], ["<td colspan=2>the mean</td>", r"3 \timestwo 4"])
        document = _document([(1, "equation", "themean")])
        document.blocks[0].block_type = BlockType.EQUATION
        self.assertEqual(restore_spaces(document, reference)[1], [])

    def test_only_spaces_are_added_and_the_input_is_not_changed(self):
        rows = [(1, "text", "TheMean\nofthe data, themean (2, 3)")]
        document = _document(rows)
        fixed, fixes = restore_spaces(document, {1: "The mean of the data"})
        self.assertEqual(len(fixes), 3)
        self.assertEqual(document.blocks[0].text, rows[0][2])
        self.assertEqual(
            fixed.blocks[0].text.replace(" ", ""), document.blocks[0].text.replace(" ", "")
        )


if __name__ == "__main__":
    unittest.main()
