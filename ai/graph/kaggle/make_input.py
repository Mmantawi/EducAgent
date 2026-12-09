"""Bundle the graph code and one or more sections files into one zip to upload to Kaggle.

    python ai/graph/kaggle/make_input.py g4t1=data/g4t1/sections.jsonl g5t1=data/g5t1/sections.jsonl

Each book gets a short name, which the notebook uses for its output folder. Writes
data/kaggle/eduagent-kg-input.zip (Kaggle unzips datasets automatically). Keep the Kaggle
dataset private: it contains the textbooks' text.

For question_bank.ipynb, bundle the books' existing graphs too (the preset books in
eduagent_kg/question_bank/cli.py), into data/kaggle/eduagent-qb-input.zip:

    python ai/graph/kaggle/make_input.py --question-bank

For junyi_prerequisites.ipynb, bundle the code and Junyi's exercise names, topics and areas
(never its own prerequisite map) into data/kaggle/eduagent-junyi-input.zip:

    python ai/graph/kaggle/make_input.py --junyi
"""

import csv
import io
import re
import sys
import zipfile
from pathlib import Path

GRAPH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = GRAPH_ROOT.parents[1]


def main() -> int:
    if sys.argv[1:] == ["--question-bank"]:
        return bundle_question_bank()
    if sys.argv[1:] == ["--junyi"]:
        return bundle_junyi()
    books: dict[str, Path] = {}
    for argument in sys.argv[1:]:
        name, separator, path = argument.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in books:
            print(f"Expected a unique name=path, got: {argument}\n\n{__doc__}")
            return 2
        books[name] = Path(path).resolve()
        if not books[name].is_file():
            print(f"Sections file not found: {books[name]}")
            return 2
    if not books:
        print(__doc__)
        return 2
    out = REPO_ROOT / "data" / "kaggle" / "eduagent-kg-input.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        _write_code(archive)
        for name, path in books.items():
            archive.write(path, f"sections/{name}.jsonl")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB) with {', '.join(books)}")
    return 0


def bundle_question_bank() -> int:
    """Sections and the graph each book's questions get tagged against, by preset name."""
    sys.path.insert(0, str(GRAPH_ROOT))
    from eduagent_kg.question_bank.cli import BOOKS

    missing = [path for paths in BOOKS.values() for path in paths[:2] if not (REPO_ROOT / path).is_file()]
    if missing:
        print("Not found:", *missing, sep="\n  ")
        return 2
    out = REPO_ROOT / "data" / "kaggle" / "eduagent-qb-input.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        _write_code(archive)
        banks = []
        for name, (sections, graph, output) in BOOKS.items():
            archive.write(REPO_ROOT / sections, f"sections/{name}.jsonl")
            archive.write(REPO_ROOT / graph, f"graphs/{name}.json")
            bank = REPO_ROOT / output / "question-bank.jsonl"
            if bank.is_file():  # for question_variants.ipynb
                archive.write(bank, f"banks/{name}.jsonl")
                banks.append(name)
            # Saved model answers of an earlier variants run: a rerun only asks for what changed.
            for raw in sorted((REPO_ROOT / output / "generated-raw").glob("*.json")):
                archive.write(raw, f"generated-raw/{name}/{raw.name}")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB) with {', '.join(BOOKS)}; "
          f"question banks: {', '.join(banks) or 'none'}")
    return 0


def bundle_junyi() -> int:
    table = REPO_ROOT / "data" / "external" / "junyi2015" / "junyi_Exercise_table.csv"
    if not table.is_file():
        print(f"Not found: {table}")
        return 2
    with table.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key: row[key] for key in ("name", "topic", "area")} for row in csv.DictReader(handle)]
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=["name", "topic", "area"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = REPO_ROOT / "data" / "kaggle" / "eduagent-junyi-input.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        _write_code(archive)
        archive.writestr("junyi/exercises.csv", text.getvalue())
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB) with {len(rows)} exercises")
    return 0


def _write_code(archive: zipfile.ZipFile) -> None:
    for path in sorted((GRAPH_ROOT / "eduagent_kg").rglob("*.py")):
        archive.write(path, path.relative_to(GRAPH_ROOT).as_posix())


if __name__ == "__main__":
    raise SystemExit(main())
