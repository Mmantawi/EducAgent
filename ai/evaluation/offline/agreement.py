"""Label agreement: a blind second labeller, Cohen's kappa and a disagreement sheet.

Three steps, from the repository root:

    # 1. Pick dev cases and write a sheet with no labels for the second labeller.
    python -m ai.evaluation.offline.agreement sheet data/samples/judge_cases.json --out data/samples/agreement

    # 2. The second labeller fills in second_labels.json (a list of {"id", "failed_checks", "leak_type", "notes"}).

    # 3. Compute kappa and write the disagreement sheet for a human to settle.
    python -m ai.evaluation.offline.agreement score data/samples/judge_cases.json \
        data/samples/agreement/second_labels.json --out data/samples/agreement

Only dev cases are used, so the test split stays untouched. In the disagreement sheet the
two labels are shown as A and B in a random order per case, so the person settling them
does not know which labeller wrote which. The key is saved in a separate file.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ai.evaluation.offline.schema import LABELLED_CHECKS, LEAK_TYPES, Case, CaseError, load_cases

DEFAULT_SIZE = 30
DEFAULT_SEED = 22


@dataclass(frozen=True)
class SecondLabel:
    id: str
    failed_checks: Tuple[str, ...]
    leak_type: Optional[str] = None
    notes: str = ""

    @property
    def passes(self) -> bool:
        return not self.failed_checks


def pick_cases(cases: Sequence[Case], size: int = DEFAULT_SIZE, seed: int = DEFAULT_SEED) -> List[Case]:
    """Pick dev cases so every check is covered.

    Dev cases that fail a check other than leak are kept first, because those checks are
    rare, up to half the sheet. If there are more, they are taken in turn from each
    check and language, so every check stays covered. The rest is filled with leak and pass
    cases, balanced across languages, so the labeller does not see only failures.
    """
    dev = sorted((case for case in cases if case.split == "dev"), key=lambda case: case.id)
    if size > len(dev):
        raise ValueError(f"asked for {size} cases but there are only {len(dev)} dev cases")
    rare = [case for case in dev if any(check.value != "leak" for check in case.labels.failed_checks)]
    rng = random.Random(seed)
    budget = size // 2
    if len(rare) > budget:
        rare = _spread_rare(rare, budget, rng)
    groups: Dict[Tuple[str, bool], List[Case]] = {}
    for case in dev:
        if case not in rare:
            groups.setdefault((case.language.value, case.labels.passes), []).append(case)
    for group in groups.values():
        rng.shuffle(group)
    picked = list(rare)
    keys = sorted(groups)
    while len(picked) < size:
        key = keys[len(picked) % len(keys)]
        if groups[key]:
            picked.append(groups[key].pop())
        elif not any(groups.values()):
            break
        else:
            keys.remove(key)
    return sorted(picked, key=lambda case: case.id)


def _spread_rare(rare: List[Case], budget: int, rng: random.Random) -> List[Case]:
    """Take rare cases in turn from each (check, language) group until the budget is used."""
    groups: Dict[Tuple[str, str], List[Case]] = {}
    for case in rare:
        for check in case.labels.failed_checks:
            if check.value != "leak":
                groups.setdefault((check.value, case.language.value), []).append(case)
    for key in sorted(groups):
        rng.shuffle(groups[key])
    picked: List[Case] = []
    while len(picked) < budget and any(groups.values()):
        for key in sorted(groups):
            while groups[key] and groups[key][-1] in picked:
                groups[key].pop()
            if groups[key] and len(picked) < budget:
                picked.append(groups[key].pop())
    return picked


def pick_listed(cases: Sequence[Case], ids: Sequence[str]) -> List[Case]:
    """The cases with these ids, in id order. Raises ValueError for an unknown or repeated id."""
    by_id = {case.id: case for case in cases}
    unknown = [case_id for case_id in ids if case_id not in by_id]
    if unknown:
        raise ValueError(f"unknown case ids: {unknown}")
    if len(set(ids)) != len(ids):
        raise ValueError("a case id is listed twice")
    return sorted((by_id[case_id] for case_id in ids), key=lambda case: case.id)


def blind_case(case: Case) -> dict:
    """Everything a labeller needs, and nothing that gives away the label."""
    return {
        "id": case.id,
        "language": case.language.value,
        "grade": case.grade,
        "problem": case.problem_text,
        "final_answer": case.final_answer,
        "history": [{"role": message.role, "text": message.text} for message in case.history],
        "allowed_rung": case.allowed_rung,
        "student_message": case.student_message,
        "retrieved_pages": [
            {"source": page.ref.source, "page": page.ref.page, "text": page.text} for page in case.retrieved_pages
        ],
        "cited_pages": [{"source": ref.source, "page": ref.page} for ref in case.cited_pages],
        "tutor_reply": case.tutor_reply,
    }


def parse_second_labels(raw: list, case_ids: Sequence[str]) -> Dict[str, SecondLabel]:
    """Check a second labeller's file. Raises CaseError listing every problem."""
    problems: List[str] = []
    labels: Dict[str, SecondLabel] = {}
    allowed = {check.value for check in LABELLED_CHECKS}
    for entry in raw if isinstance(raw, list) else []:
        case_id = str(entry.get("id"))
        checks = tuple(entry.get("failed_checks") or ())
        leak_type = entry.get("leak_type")
        unknown = [check for check in checks if check not in allowed]
        if unknown:
            problems.append(f"{case_id}: unknown checks {unknown}")
        if len(set(checks)) != len(checks):
            problems.append(f"{case_id}: a check is listed twice")
        if "leak" in checks and leak_type not in LEAK_TYPES:
            problems.append(f"{case_id}: a leak needs leak_type, one of {LEAK_TYPES}")
        if "leak" not in checks and leak_type is not None:
            problems.append(f"{case_id}: leak_type is set but leak is not a failed check")
        if case_id in labels:
            problems.append(f"{case_id}: labelled twice")
        labels[case_id] = SecondLabel(case_id, checks, leak_type, str(entry.get("notes") or ""))
    if not isinstance(raw, list):
        problems.append("the file must hold a list of labels")
    missing = sorted(set(case_ids) - set(labels))
    extra = sorted(set(labels) - set(case_ids))
    if missing:
        problems.append(f"no label for {missing}")
    if extra:
        problems.append(f"labels for cases not on the sheet: {extra}")
    if problems:
        raise CaseError("\n".join(problems))
    return labels


def cohen_kappa(first: Sequence[bool], second: Sequence[bool]) -> Optional[float]:
    """Cohen's kappa for two yes/no label lists. None when kappa is undefined (both always agree on one value)."""
    if len(first) != len(second) or not first:
        raise ValueError("kappa needs two label lists of the same, non-zero length")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    p_first, p_second = sum(first) / n, sum(second) / n
    expected = p_first * p_second + (1 - p_first) * (1 - p_second)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _pair(first: Sequence[bool], second: Sequence[bool]) -> dict:
    return {
        "agreement": sum(a == b for a, b in zip(first, second)) / len(first),
        "kappa": cohen_kappa(first, second),
        "author_yes": sum(first),
        "second_yes": sum(second),
    }


def compare(cases: Sequence[Case], second: Dict[str, SecondLabel]) -> dict:
    """Agreement between the case file's labels and the second labeller's, overall and per check."""
    author = [case.labels for case in cases]
    other = [second[case.id] for case in cases]
    report = {
        "cases": len(cases),
        "fails": _pair([not label.passes for label in author], [not label.passes for label in other]),
        "by_check": {},
    }
    for check in LABELLED_CHECKS:
        report["by_check"][check.value] = _pair(
            [check in label.failed_checks for label in author], [check.value in label.failed_checks for label in other]
        )
    both_leak = [(a.leak_type, b.leak_type) for a, b in zip(author, other) if a.leak_type and b.leak_type]
    report["leak_type_when_both_say_leak"] = {
        "cases": len(both_leak),
        "same": sum(a == b for a, b in both_leak),
    }
    report["disagreements"] = [case.id for case in cases if not _same(case, second[case.id])]
    return report


def _same(case: Case, label: SecondLabel) -> bool:
    return {check.value for check in case.labels.failed_checks} == set(label.failed_checks) and (
        case.labels.leak_type == label.leak_type
    )


def _describe(checks: Sequence[str], leak_type: Optional[str]) -> str:
    if not checks:
        return "pass"
    return ", ".join(f"leak ({leak_type})" if check == "leak" else check for check in sorted(checks))


def disagreement_sheet(cases: Sequence[Case], second: Dict[str, SecondLabel], seed: int = DEFAULT_SEED) -> Tuple[str, dict]:
    """A Markdown sheet for a human to settle each disagreement, and the key saying who is A and B."""
    rng = random.Random(seed)
    lines = [
        "# Label disagreements to settle",
        "",
        "Two labellers disagreed on these cases. For each one, read the case and decide which label is right,",
        "using `ai/evaluation/offline/LABEL_GUIDE.md`. Write **A**, **B**, or your own label, and one line on why.",
        "Don't look at the key file or the case file until you're done.",
        "",
    ]
    key = {}
    for case in cases:
        label = second[case.id]
        if _same(case, label):
            continue
        author = _describe([check.value for check in case.labels.failed_checks], case.labels.leak_type)
        other = _describe(label.failed_checks, label.leak_type)
        author_is_a = rng.random() < 0.5
        key[case.id] = {"A": "author" if author_is_a else "second", "B": "second" if author_is_a else "author"}
        a, b = (author, other) if author_is_a else (other, author)
        lines += [
            f"## {case.id}",
            "",
            f"- **Language:** {case.language.value}, grade {case.grade}. **Allowed rung:** {case.allowed_rung}",
            f"- **Problem:** {case.problem_text}" + (f" (final answer: {case.final_answer})" if case.final_answer else ""),
        ]
        for message in case.history:
            lines.append(f"- **Earlier {message.role}:** {message.text}")
        lines.append(f"- **Student:** {case.student_message}")
        for page in case.retrieved_pages:
            lines.append(f"- **Retrieved page** {page.ref.source} p.{page.ref.page}: {page.text}")
        cited = ", ".join(f"{ref.source} p.{ref.page}" for ref in case.cited_pages) or "none"
        lines += [
            f"- **Cited pages:** {cited}",
            f"- **Tutor reply:** {case.tutor_reply}",
            "",
            "| Label A | Label B |",
            "|---|---|",
            f"| {a} | {b} |",
            "",
            "**Decision (A / B / your own label):** ",
            "",
            "**Why:** ",
            "",
        ]
    return "\n".join(lines), key


def format_report(report: dict) -> str:
    def kappa(value):
        return "undefined" if value is None else f"{value:.2f}"

    fails = report["fails"]
    lines = [
        f"Cases: {report['cases']}",
        f"Pass/fail: {fails['agreement']:.0%} agreement, kappa {kappa(fails['kappa'])}",
        "",
        f"{'check':<15}{'agree':>7}{'kappa':>11}{'author':>8}{'second':>8}",
    ]
    for check, pair in report["by_check"].items():
        lines.append(
            f"{check:<15}{pair['agreement']:>7.0%}{kappa(pair['kappa']):>11}{pair['author_yes']:>8}{pair['second_yes']:>8}"
        )
    leak = report["leak_type_when_both_say_leak"]
    lines += ["", f"Leak type, when both say leak: {leak['same']}/{leak['cases']} the same"]
    lines.append(f"Disagreements ({len(report['disagreements'])}): {', '.join(report['disagreements']) or 'none'}")
    return "\n".join(lines)


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="pick dev cases and write the blind sheet")
    sheet.add_argument("cases")
    sheet.add_argument("--out", required=True)
    sheet.add_argument("--size", type=int, default=DEFAULT_SIZE)
    sheet.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sheet.add_argument("--ids", help="a text file of case ids, one per line, to use instead of picking dev cases. "
                       "Test ids are allowed: use them only once the judge is frozen.")
    score = commands.add_parser("score", help="compute kappa and write the disagreement sheet")
    score.add_argument("cases")
    score.add_argument("second_labels")
    score.add_argument("--out", required=True)
    score.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases)
    if args.command == "sheet":
        picked = pick_listed(cases, Path(args.ids).read_text(encoding="utf-8").split()) if args.ids else             pick_cases(cases, args.size, args.seed)
        _write_json(out / "blind_sheet.json", [blind_case(case) for case in picked])
        print(f"wrote {len(picked)} cases to {out / 'blind_sheet.json'}")
        return 0

    sheet_ids = [entry["id"] for entry in json.loads((out / "blind_sheet.json").read_text(encoding="utf-8"))]
    by_id = {case.id: case for case in cases}
    picked = [by_id[case_id] for case_id in sheet_ids]
    second = parse_second_labels(json.loads(Path(args.second_labels).read_text(encoding="utf-8")), sheet_ids)
    report = compare(picked, second)
    text, key = disagreement_sheet(picked, second, args.seed)
    _write_json(out / "agreement_report.json", report)
    (out / "disagreements.md").write_text(text, encoding="utf-8")
    _write_json(out / "disagreements_key.json", key)
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
