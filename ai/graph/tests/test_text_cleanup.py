import unittest
import unittest.mock
from pathlib import Path

from eduagent_kg.parsing.mineru import MinerUParser
from eduagent_kg.parsing.text_cleanup import shorten_repeated_characters


class TextCleanupTests(unittest.TestCase):
    def test_shortens_letter_runs_only(self):
        self.assertEqual(shorten_repeated_characters("800 ÷ 0.01 = " + "兩" * 752), "800 ÷ 0.01 = 兩兩兩")
        self.assertEqual(shorten_repeated_characters("a" * 25 + "b"), "aaab")
        layout = "Lesson 3 " + "." * 40 + " 12 and " + "_" * 30 + " and " + "-" * 25
        self.assertEqual(shorten_repeated_characters(layout), layout)
        self.assertEqual(shorten_repeated_characters("1000000 and " + "x" * 19), "1000000 and " + "x" * 19)

    def test_parser_cleans_block_text(self):
        payload = {"pdf_info": [{"page_idx": 0, "para_blocks": [
            {"type": "text", "lines": [{"spans": [{"content": "6 × 9 = " + "兩" * 300}]}]}]}]}
        parser = MinerUParser.__new__(MinerUParser)
        parser._path = "mineru-kit"
        with unittest.mock.patch.object(MinerUParser, "version", "test"), \
                unittest.mock.patch.object(MinerUParser, "name", "mineru"):
            document = parser._convert(payload, pdf_path=Path("book.pdf"), document_id="d", book_id="b",
                                       title="t", content_hash="0" * 64, grade=5, subject="mathematics",
                                       original_language="en")
        self.assertEqual(document.blocks[0].text, "6 × 9 = 兩兩兩")


if __name__ == "__main__":
    unittest.main()
