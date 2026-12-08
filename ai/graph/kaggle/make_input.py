"""Bundle the graph code and one or more sections files into one zip to upload to Kaggle.

    python ai/graph/kaggle/make_input.py g4t1=data/g4t1/sections.jsonl g5t1=data/g5t1/sections.jsonl

Each book gets a short name, which the notebook uses for its output folder. Writes
data/kaggle/eduagent-kg-input.zip (Kaggle unzips datasets automatically). Keep the Kaggle
dataset private: it contains the textbooks' text.
"""

import re
import sys
import zipfile
from pathlib import Path

GRAPH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = GRAPH_ROOT.parents[1]


def main() -> int:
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
        for path in sorted((GRAPH_ROOT / "eduagent_kg").rglob("*.py")):
            archive.write(path, path.relative_to(GRAPH_ROOT).as_posix())
        for name, path in books.items():
            archive.write(path, f"sections/{name}.jsonl")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB) with {', '.join(books)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
