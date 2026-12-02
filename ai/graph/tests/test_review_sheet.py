import csv
import tempfile
import unittest
from pathlib import Path

from eduagent_kg.resolution.merger import HierarchicalGraphMerger
from eduagent_kg.schemas.enums import NodeType, RelationshipType, ReviewStatus
from eduagent_kg.schemas.review import ReviewItem
from eduagent_kg.validation import GraphValidator, apply_review_decisions
from eduagent_kg.validation.review_sheet import (
    DESCRIPTIONS, DUPLICATES, LINKS, export_sheets, import_sheets,
)

from test_dedup import _fragment
from test_merge import _textbook

C = NodeType.CONCEPT
NAMES = ["Table", "Data table", "Addition", "Sum"]


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _fill(path, answers):
    """answers: {item name or link 'from>to': {column: value}}."""
    rows = _read(path)
    for row in rows:
        keys = ([row["item_1"], row["item_2"]] if "item_1" in row
                else [row["item"]] if "item" in row else [f"{row['from']}>{row['to']}"])
        for key in keys:
            row.update(answers.get(key, {}))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ReviewSheetTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.graph, self.queue, _ = HierarchicalGraphMerger().merge([
            _fragment("s1", [(name, C) for name in NAMES],
                      [(RelationshipType.USES, "n3", "n2", 7)]),
            _fragment("s2", [("Subtraction", C)]),
        ], _textbook())
        ids = {n.name: n.canonical_id for n in self.graph.nodes}
        left, right = sorted((ids["Table"], ids["Data table"]))
        self.queue.items.append(ReviewItem(
            review_id=f"review:merge:{left}:{right}", category="embedding_merge_candidate",
            target_id=f"{left}|{right}", reason="Same idea?",
            payload={"left_canonical_id": left, "right_canonical_id": right, "score": 0.91}))
        self.counts = export_sheets(self.graph, self.queue, self.folder)

    def test_every_undecided_item_gets_one_row(self):
        self.assertEqual(self.counts[DUPLICATES], 1)
        self.assertEqual(self.counts[DESCRIPTIONS], 5)  # the queue had no description items yet
        links = _read(self.folder / LINKS)
        self.assertIn(("Sum", "Addition", "USES"), {(r["from"], r["to"], r["link"]) for r in links})
        (row,) = _read(self.folder / DESCRIPTIONS)[:1]
        self.assertEqual(row["description"], f"{row['item']} desc")
        self.assertEqual((row["decision"], row["new_description"], row["note"]), ("", "", ""))

    def test_filled_in_sheets_become_decisions_that_apply(self):
        _fill(self.folder / DUPLICATES, {"Table": {"decision": "approve", "note": "same thing"}})
        _fill(self.folder / DESCRIPTIONS, {
            "Addition": {"decision": "Edit", "new_description": "Putting numbers together."},
            "Sum": {"decision": "reject"},
        })
        _fill(self.folder / LINKS, {"Sum>Addition": {"decision": "approve"}})
        decisions = import_sheets(self.folder, "teacher")
        self.assertEqual(len(decisions), 4)
        self.assertEqual(decisions[0].reason, "same thing")
        graph, _ = apply_review_decisions(self.graph, self.queue, decisions)
        self.assertTrue(GraphValidator().validate(graph).is_valid)
        nodes = {n.name: n for n in graph.nodes}
        self.assertEqual(len({"Table", "Data table"} & set(nodes)), 1)
        self.assertEqual((nodes["Addition"].description, nodes["Addition"].review_status),
                         ("Putting numbers together.", ReviewStatus.APPROVED))
        self.assertEqual(nodes["Sum"].review_status, ReviewStatus.REJECTED)
        uses = [e for e in graph.relationships if e.relationship_type == RelationshipType.USES]
        self.assertEqual(uses[0].review_status, ReviewStatus.APPROVED)
        # Exported again: only the merged table and Subtraction are left to describe.
        counts = export_sheets(graph, _, self.folder / "again")
        self.assertEqual((counts[DUPLICATES], counts[DESCRIPTIONS]), (0, 2))

    def test_a_pair_added_by_hand_has_no_score(self):
        self.queue.items[-1].payload["score"] = None
        export_sheets(self.graph, self.queue, self.folder / "by_hand")
        (row,) = _read(self.folder / "by_hand" / DUPLICATES)
        self.assertEqual(row["similarity"], "")

    def test_mistakes_are_reported_with_their_line(self):
        for answers, name in (({"Addition": {"decision": "maybe"}}, DESCRIPTIONS),
                              ({"Addition": {"decision": "edit"}}, DESCRIPTIONS),
                              ({"Sum>Addition": {"decision": "edit"}}, LINKS)):
            with self.subTest(answers=answers):
                self.setUp()
                _fill(self.folder / name, answers)
                with self.assertRaisesRegex(ValueError, f"{name} line"):
                    import_sheets(self.folder, "teacher")

    def test_a_prerequisite_taught_later_is_flagged(self):
        graph, queue, _ = HierarchicalGraphMerger().merge([
            _fragment("s1", [("Addition", C)]),
            _fragment("s2", [("Sum", C), ("Addition", C)],
                      [(RelationshipType.PREREQUISITE_FOR, "n0", "n1", 8)]),
        ], _textbook())
        export_sheets(graph, queue, self.folder / "order")
        (row,) = [r for r in _read(self.folder / "order" / LINKS) if r["link"] == "PREREQUISITE_FOR"]
        self.assertIn("taught after", row["flags"])


if __name__ == "__main__":
    unittest.main()
