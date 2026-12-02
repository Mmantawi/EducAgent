"""Turn parsed textbooks into lesson sections.

``split_sections`` picks the splitter that fits the book. As a command, it turns saved MinerU
output into the sections file the Kaggle notebook reads, and prints every lesson to check:

    python -m eduagent_kg.parsing.split "Math Curriculum/Math_EN_P4_T1.pdf" \\
        --mineru data/g4t1/mineru --grade 4 --document-id egypt-moe-math-g4-t1-2026-2027-en \\
        --book-id book:egypt-moe:math:g4:t1:2026-2027:en --output data/g4t1/sections.jsonl \\
        --reference-ocr ocr_cache/Math_EN_P4_T1.json

``--mineru`` is the folder with MinerU's middle.json. If it isn't there, MinerU is run.
``--reference-ocr`` is another OCR of the same PDF, as [[page, text], ...]. It is only used to
put back spaces MinerU lost; every change is written next to the output to check.
"""

import argparse
import hashlib
import json
from pathlib import Path

from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.schemas.documents import ParsedDocument, TextbookSection

from .contents_splitter import ContentsSplitter, read_contents
from .mineru import MinerUParser
from .splitter import HierarchicalSectionSplitter
from .word_spacing import restore_spaces


def split_sections(document: ParsedDocument) -> list[TextbookSection]:
    """Use the book's contents pages if they list Unit > Concept > Lesson (Grades 4-6), and
    its headings otherwise (Grade 3)."""
    if read_contents(document) is not None:
        return ContentsSplitter().split(document)
    return HierarchicalSectionSplitter().split(document)


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Split a parsed textbook into lesson sections.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--mineru", type=Path, required=True, help="Folder with middle.json")
    parser.add_argument("--grade", type=int, required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--book-id", required=True)
    parser.add_argument("--subject", default="mathematics")
    parser.add_argument("--language", default="en")
    parser.add_argument("--output", type=Path, required=True, help="Sections JSONL to write")
    parser.add_argument("--reference-ocr", type=Path, help="Other OCR used to restore lost spaces")
    args = parser.parse_args(argv)

    document = MinerUParser().parse(
        args.pdf, artifact_dir=args.mineru, reuse_artifact=True,
        document_id=args.document_id, book_id=args.book_id, title=args.document_id,
        content_hash=hashlib.sha256(args.pdf.read_bytes()).hexdigest(), grade=args.grade,
        subject=args.subject, original_language=args.language,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.reference_ocr:
        reference = json.loads(args.reference_ocr.read_text(encoding="utf-8"))
        document, fixes = restore_spaces(document, {page: text for page, text in reference})
        changes = args.output.with_suffix(".spacing.txt")
        changes.write_text(
            "".join(f"p.{fix.page}\t{fix.before}\t{fix.after}\n" for fix in fixes), encoding="utf-8"
        )
        print(f"{len(fixes)} lost spaces restored; every change is in {changes}")
    sections = split_sections(document)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for section in sections:
            stream.write(section.model_dump_json() + "\n")

    parent = None
    for section in sections:
        if section.heading_path[:-1] != parent:
            parent = section.heading_path[:-1]
            print(" > ".join(parent))
        print(f"   p.{section.page_start}-{section.page_end}  {len(section.text.split()):>5} words  "
              f"{section.heading}")
        for warning in section.warnings:
            print(f"      WARNING: {warning}")
    flagged = sum(bool(section.warnings) for section in sections)
    print(f"{len(sections)} sections ({flagged} with warnings) written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
