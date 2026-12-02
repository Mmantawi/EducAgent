"""Run from the repository root: python -m unittest discover -s ai/rag/tests -t .

The index tests need chromadb and are skipped without it. They use a small fake embedder, so
no model is downloaded.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from ai.evaluation.turn import pages_from_retrieval
from ai.rag.chunking import chunk_sections, split_text
from ai.rag.evaluate import evaluate, load_questions
from ai.rag.index import build_index, open_index
from ai.rag.search import BM25, CurriculumRetriever, rrf

HAS_CHROMA = importlib.util.find_spec("chromadb") is not None
VOCABULARY = ["division", "remainder", "length", "kilometer"]


def fake_embed(texts):
    return [[0.01] + [float(text.lower().count(word)) for word in VOCABULARY] for text in texts]


def section(section_id, lesson, text, page_start, page_end, grade=3, source="book-g3"):
    return {
        "section_id": section_id, "document_id": source, "grade": grade,
        "heading_path": ["Chapter 1", lesson], "page_start": page_start, "page_end": page_end,
        "text": f"{lesson}\n{text}",
    }


SECTIONS = [
    section("sec:div", "1-1 Division", "Division shares things equally.", 10, 12),
    # Starts on the same page as the section above.
    section("sec:rem", "1-2 Remainders", "The remainder is left after division.", 10, 14),
    section("sec:len", "1-3 Length", "A kilometer is a unit of length.", 20, 21),
]
OTHER_BOOK = [section("sec:g4", "1-1 Division", "Long division.", 5, 6, grade=4, source="book-g4")]


class ChunkingTest(unittest.TestCase):
    def test_pieces_respect_the_size_and_repeat_whole_lines(self):
        pieces = split_text("a b c\nd e\nf g h\ni j", size=6, overlap=2)
        self.assertEqual(pieces, ["a b c\nd e", "d e\nf g h", "i j"])

    def test_a_long_line_is_cut_into_overlapping_windows_without_losing_words(self):
        words = [str(i) for i in range(25)]
        pieces = split_text(" ".join(words), size=10, overlap=2)
        self.assertTrue(all(len(piece.split()) <= 10 for piece in pieces))
        self.assertEqual({word for piece in pieces for word in piece.split()}, set(words))

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            split_text("a", size=5, overlap=5)

    def test_chunks_keep_the_section_link_and_index_the_titles(self):
        chunk = chunk_sections(SECTIONS)[0]
        self.assertEqual((chunk.section_id, chunk.page_start, chunk.page_end), ("sec:div", 10, 12))
        self.assertEqual(chunk.text, "Division shares things equally.")
        self.assertTrue(chunk.indexed_text.startswith("Chapter 1 > 1-1 Division\n"))

    def test_title_only_sections_get_no_chunks(self):
        title = {**SECTIONS[0], "heading_path": ["Chapter 1"], "text": "Chapter 1"}
        self.assertEqual(chunk_sections([title]), [])


class RankingTest(unittest.TestCase):
    def test_bm25_prefers_the_matching_document(self):
        scores = BM25(["adding numbers", "dividing with remainders"]).scores("what is a remainder")
        self.assertEqual(scores[0], 0)
        self.assertGreater(scores[1], 0)

    def test_rrf_rewards_items_found_by_both_rankings(self):
        self.assertEqual(rrf([1, 2], [2, 3])[0][0], 2)


class QuestionFileTest(unittest.TestCase):
    def test_every_question_says_what_is_correct(self):
        for question in load_questions():
            self.assertTrue(question["question"] and question["source"])
            self.assertEqual(len({"lessons", "pages"} & set(question)), 1, question)


@unittest.skipUnless(HAS_CHROMA, "chromadb is not installed")
class IndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Chroma keeps its files open, so Windows can't always delete the folder at the end.
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.folder.name)
        cls.books = [cls.root / "g3.json", cls.root / "g4.json"]
        for path, sections in zip(cls.books, (SECTIONS, OTHER_BOOK)):
            path.write_text(json.dumps({"sections": sections}), encoding="utf-8")
        cls.db = cls.root / "db"
        build_index(cls.books, cls.db, embed=fake_embed)
        cls.retriever = CurriculumRetriever.open(cls.db, embed=fake_embed)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_chunks_survive_the_round_trip_through_chroma(self):
        expected = chunk_sections(SECTIONS + OTHER_BOOK)
        self.assertEqual(
            sorted(self.retriever.chunks, key=lambda c: c.chunk_id),
            sorted(expected, key=lambda c: c.chunk_id),
        )

    def test_every_method_finds_the_right_section(self):
        for method in ("dense", "bm25", "hybrid"):
            with self.subTest(method=method):
                hits = self.retriever.search("length of a kilometer", method=method)
                self.assertEqual(hits[0].chunk.section_id, "sec:len")

    def test_grade_filter(self):
        for method in ("dense", "bm25", "hybrid"):
            with self.subTest(method=method):
                hits = self.retriever.search("division", grade=4, method=method)
                self.assertEqual([hit.chunk.section_id for hit in hits], ["sec:g4"])

    def test_keyword_search_skips_chunks_with_no_shared_word(self):
        self.assertEqual(self.retriever.search("photosynthesis", method="bm25"), [])

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search("division", method="magic")

    def test_judge_receives_every_section_even_when_start_pages_match(self):
        results = self.retriever.retrieve_pages("division remainder", grade=3)
        first = results[0]
        self.assertEqual((first["page"], first["page_end"]), (10, 14))
        self.assertEqual(set(first["section_ids"]), {"sec:div", "sec:rem"})
        pages = pages_from_retrieval(results)
        self.assertEqual(len(pages), len(results))
        self.assertIn("shares things equally", pages[0].text)
        self.assertIn("left after division", pages[0].text)

    def test_retrieve_pages_stops_at_n_pages(self):
        self.assertEqual(len(self.retriever.retrieve_pages("division", n_pages=1)), 1)

    def test_evaluate_counts_hits_misses_and_skips(self):
        result = evaluate(self.retriever, [
            {"question": "kilometer length", "source": "book-g3", "lessons": ["1-3"]},
            {"question": "kilometer length", "source": "book-g3", "pages": [21]},
            {"question": "kilometer length", "source": "book-g3", "lessons": ["9-9"]},
            {"question": "anything", "source": "not-indexed", "pages": [1]},
        ])
        self.assertEqual((result.total, result.hits, result.skipped), (3, 2, 1))
        self.assertEqual(len(result.misses), 1)

    def test_rebuilding_replaces_the_index(self):
        db = self.root / "rebuilt"
        build_index(self.books, db, embed=fake_embed)
        build_index(self.books[1:], db, embed=fake_embed)
        self.assertEqual(open_index(db).count(), 1)

    def test_failed_embedding_keeps_the_old_index(self):
        db = self.root / "kept"
        count = build_index(self.books, db, embed=fake_embed)

        def broken(texts):
            raise RuntimeError("model unavailable")

        with self.assertRaises(RuntimeError):
            build_index(self.books, db, embed=broken)
        self.assertEqual(open_index(db).count(), count)

    def test_same_book_twice_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate section_id"):
            build_index([self.books[0]] * 2, self.root / "twice", embed=fake_embed)

    def test_missing_index_says_how_to_build_it(self):
        with self.assertRaisesRegex(FileNotFoundError, "ai.rag.cli build"):
            open_index(self.root / "nowhere")


if __name__ == "__main__":
    unittest.main()
