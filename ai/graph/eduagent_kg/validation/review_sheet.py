"""Review a graph in spreadsheets instead of JSON.

    python -m eduagent_kg.validation.review_sheet export --graph <graph.json> --queue <queue.json> --output <folder>
    python -m eduagent_kg.validation.review_sheet import <folder> --reviewer <name> --output decisions.json

``export`` writes three CSV files, in the order to review them:

1. ``1-duplicates.csv``: are the two items the same idea? Merging changes links, so first.
2. ``2-descriptions.csv``: is the description correct? It stays hidden until approved.
   ``edit`` approves the text in ``new_description`` instead.
3. ``3-links.csv``: should the link be used? Links a student never sees until approved.

Fill in ``decision`` (approve, reject or edit; leave it empty to decide later) and optionally
``note``. ``import`` turns the filled-in files into the decisions file that
``python -m eduagent_kg.validation.review_cli`` applies. Don't change ``review_id``.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from eduagent_kg.files import write_json_atomic
from eduagent_kg.ontology import LEARNING_NODES
from eduagent_kg.resolution.merger import DESCRIPTION_CATEGORY, sync_description_reviews
from eduagent_kg.schemas.enums import DecisionType, NodeType, RelationshipType, ReviewStatus
from eduagent_kg.schemas.graph import CanonicalGraph
from eduagent_kg.schemas.review import ReviewDecision, ReviewQueue
from eduagent_kg.validation.review import LINK_CATEGORIES, MERGE_CATEGORIES

DUPLICATES, DESCRIPTIONS, LINKS = "1-duplicates.csv", "2-descriptions.csv", "3-links.csv"
CHOICES = {"approve": DecisionType.APPROVE, "reject": DecisionType.REJECT, "edit": DecisionType.EDIT}
# Wording the prerequisite model used for "related", not "needed first".
WEAK = ("helps", "reinforces", "provides a foundation", "similar", "related", "familiarity")


def export_sheets(graph: CanonicalGraph, queue: ReviewQueue, folder: Path) -> dict[str, int]:
    """Write the three files for every undecided item; returns rows per file."""
    nodes = {node.canonical_id: node for node in graph.nodes}
    lessons = {
        node.attributes.get("section_id"): (number, node.name) for number, node in enumerate(
            sorted((n for n in graph.nodes if n.node_type == NodeType.SOURCE_SECTION),
                   key=lambda n: min((p.page_start, p.section_id) for p in n.provenance)), 1)
    }

    def first_lesson(node_id: str) -> tuple[int, str]:
        found = [lessons[p.section_id] for p in nodes[node_id].provenance if p.section_id in lessons]
        return min(found) if found else (0, "")

    def where(node_id: str) -> str:
        return " | ".join(name for _, name in sorted({lessons[p.section_id] for p in nodes[node_id].provenance
                                                      if p.section_id in lessons}))  # book order

    items = [i for i in sync_description_reviews(graph, queue.items)
             if i.status == ReviewStatus.CANDIDATE]
    links = {e.canonical_id: e for e in graph.relationships + graph.candidate_relationships}
    no_quote = {i.target_id for i in items if i.category == "missing_evidence"}
    conflicts = {link for i in items if i.category == "contradictory_relationships"
                 for link in i.payload.get("relationship_ids", [])}

    duplicates = []
    for item in items:
        if item.category not in MERGE_CATEGORIES:
            continue
        left, right = (nodes[item.payload[key]] for key in ("left_canonical_id", "right_canonical_id"))
        duplicates.append((first_lesson(left.canonical_id), {
            "review_id": item.review_id, "type": left.node_type.value,
            "item_1": left.name, "lesson_1": where(left.canonical_id), "description_1": left.description,
            "item_2": right.name, "lesson_2": where(right.canonical_id), "description_2": right.description,
            # Pairs a person added have no score.
            "similarity": "" if item.payload.get("score") is None else round(float(item.payload["score"]), 3),
            "note_from_pipeline": item.reason,
        }))

    descriptions = []
    for item in items:
        if item.category != DESCRIPTION_CATEGORY:
            continue
        descriptions.append((first_lesson(item.target_id), {
            "review_id": item.review_id, "type": item.payload["node_type"],
            "item": item.payload["name"], "lesson": where(item.target_id),
            "description": item.payload["description"],
            "textbook_quotes": " | ".join(dict.fromkeys(item.payload.get("quotes", []))),
        }))

    link_rows = []
    for item in items:
        if item.category not in LINK_CATEGORIES or item.target_id not in links:
            continue
        edge = links[item.target_id]
        source, target = edge.source_canonical_id, edge.target_canonical_id
        why = edge.description or edge.rationale or ""
        flags = []
        if edge.relationship_type == RelationshipType.PREREQUISITE_FOR:
            if first_lesson(source) > first_lesson(target):
                flags.append("taught after the item that needs it")
            if any(word in why.lower() for word in WEAK):
                flags.append("reason sounds related, not needed first")
        if edge.canonical_id in no_quote:
            flags.append("no textbook quote")
        if edge.canonical_id in conflicts:
            flags.append("conflicts with the opposite link")
        link_rows.append(((
            nodes[source].node_type in LEARNING_NODES, first_lesson(target), edge.relationship_type.value,
        ), {
            "review_id": item.review_id, "link": edge.relationship_type.value,
            "from": nodes[source].name, "from_lesson": where(source),
            "to": nodes[target].name, "to_lesson": where(target),
            "suggested_by_model": "yes" if item.category == "inferred_prerequisite" else "",
            "strength": edge.strength, "reason": why,
            "textbook_quote": " | ".join(dict.fromkeys(
                p.evidence_text for p in edge.provenance if p.evidence_text)),
            "flags": "; ".join(flags),
        }))

    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows, extra in ((DUPLICATES, duplicates, []), (DESCRIPTIONS, descriptions, ["new_description"]),
                              (LINKS, link_rows, [])):
        rows = [row for _, row in sorted(rows, key=lambda pair: (pair[0], str(pair[1])))]
        _write_csv(folder / name, rows, ["decision", *extra, "note"])
        counts[name] = len(rows)
    return counts


def import_sheets(folder: Path, reviewer: str) -> list[ReviewDecision]:
    """Decisions from the filled-in files, duplicates first. Empty rows are skipped."""
    decisions, problems = [], []
    for name in (DUPLICATES, DESCRIPTIONS, LINKS):
        path = folder / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                choice = (row.get("decision") or "").strip().lower()
                if not choice:
                    continue
                where = f"{name} line {line}"
                if choice not in CHOICES:
                    problems.append(f"{where}: decision must be approve, reject, edit or empty, not {choice!r}")
                    continue
                payload = None
                if CHOICES[choice] == DecisionType.EDIT:
                    text = (row.get("new_description") or "").strip()
                    if name != DESCRIPTIONS or not text:
                        problems.append(f"{where}: 'edit' is only for descriptions, with new_description filled in")
                        continue
                    payload = {"description": text}
                decisions.append(ReviewDecision(
                    target_id=row["review_id"].strip(), reviewer_id=reviewer, decision=CHOICES[choice],
                    reason=(row.get("note") or "").strip() or f"{choice} in {name}",
                    replacement_payload=payload,
                ))
    if problems:
        raise ValueError("Fix these rows first:\n" + "\n".join(problems))
    return decisions


def _write_csv(path: Path, rows: list[dict], to_fill: list[str]) -> None:
    columns = [*(rows[0] if rows else {"review_id": None}), *to_fill]
    # utf-8-sig so Excel opens it with the right characters.
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: "" if v is None else v for k, v in row.items()},
                             **{k: "" for k in to_fill}})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review a graph in spreadsheets.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Write the CSV files to review")
    export.add_argument("--graph", type=Path, required=True)
    export.add_argument("--queue", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True, help="Folder for the CSV files")
    read = commands.add_parser("import", help="Turn filled-in CSV files into a decisions file")
    read.add_argument("folder", type=Path)
    read.add_argument("--reviewer", required=True, help="Who reviewed, kept with every decision")
    read.add_argument("--output", type=Path, required=True, help="decisions.json for review_cli")
    args = parser.parse_args(argv)

    if args.command == "export":
        graph = CanonicalGraph.model_validate_json(args.graph.read_text(encoding="utf-8"))
        queue = ReviewQueue.model_validate_json(args.queue.read_text(encoding="utf-8"))
        for name, count in export_sheets(graph, queue, args.output).items():
            print(f"{count:>5} rows  {args.output / name}")
        return 0
    decisions = import_sheets(args.folder, args.reviewer)
    write_json_atomic(args.output, [d.model_dump(mode="json") for d in decisions])
    counts = defaultdict(int)
    for decision in decisions:
        counts[decision.decision.value] += 1
    print(json.dumps({"decisions": len(decisions), **counts, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
