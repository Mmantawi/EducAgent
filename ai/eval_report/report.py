"""Turn metrics.json into a PDF report: the graph alone, RAG alone, and both together.

    py -3.11 -m ai.eval_report.report --metrics data/eval/metrics.json --output data/eval/rag-graph-evaluation.pdf
"""
from __future__ import annotations

import argparse
import json
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INK, MUTED, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3, fixed order
A4 = (8.27, 11.69)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": RULE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


class Page:
    """A text-flow page: write() moves down; chart() and table() take the next block."""

    png_dir: Path | None = None  # also save each page as an image, to check the layout

    def __init__(self, pdf, number: int):
        self.pdf, self.number = pdf, number
        self.fig = plt.figure(figsize=A4, facecolor=SURFACE)
        self.y = 0.95

    def title(self, text, sub=None):
        self.fig.text(0.07, self.y, text, fontsize=17, weight="bold")
        self.y -= 0.03
        if sub:
            self.fig.text(0.07, self.y, sub, fontsize=9.5, color=MUTED)
            self.y -= 0.025
        self.y -= 0.01

    def heading(self, text):
        self.y -= 0.008
        self.fig.text(0.07, self.y, text, fontsize=12, weight="bold")
        self.y -= 0.025

    def write(self, text, size=9, width=105, color=INK, indent=0.07, gap=0.006):
        for paragraph in text.split("\n"):
            bullet = paragraph.startswith("- ")
            lines = textwrap.wrap(paragraph[2:] if bullet else paragraph, width - (3 if bullet else 0)) or [""]
            for i, line in enumerate(lines):
                x = indent + (0.018 if bullet else 0)
                if bullet and i == 0:
                    self.fig.text(indent + 0.004, self.y, "•", fontsize=size, color=color)
                self.fig.text(x, self.y, line, fontsize=size, color=color)
                self.y -= size * 0.0019
            self.y -= gap

    def table(self, header, rows, widths, size=8.2, first_bold=False):
        # Wrap each cell to its column (about 0.5 x font size per character, in points), and make
        # every row as tall as its longest cell.
        usable = 0.86 * A4[0] * 72
        cells = [[textwrap.fill(str(text), max(4, int(w * usable / (size * 0.6) - 2)))
                  for text, w in zip(row, widths)] for row in [header, *rows]]
        lines = [max(cell.count("\n") + 1 for cell in row) for row in cells]
        line = size * 1.32 / 72 / A4[1]
        heights = [n * line + 0.009 for n in lines]
        height = sum(heights)
        ax = self.fig.add_axes([0.07, self.y - height, 0.86, height])
        ax.axis("off")
        table = ax.table(cellText=cells, colWidths=widths, loc="upper left", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(size)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(RULE)
            cell.set_linewidth(0.5)
            cell.set_height(heights[r] / height)
            cell.PAD = 0.03
            cell.get_text().set_va("center")
            if r == 0:
                cell.set_text_props(weight="bold", color=INK)
                cell.set_facecolor("#f2f2f2")
            elif c == 0 and first_bold:
                cell.set_text_props(weight="bold")
        self.y -= height + 0.022

    def chart(self, height=0.2, left=0.12, width=0.8, legend_above=True):
        self.y -= 0.035 if legend_above else 0.008  # room for a legend above the plot
        ax = self.fig.add_axes([left, self.y - height, width, height])
        self.y -= height + 0.05
        return ax

    def save(self):
        self.fig.text(0.07, 0.025, "EducAgent: RAG and knowledge-graph evaluation", fontsize=7.5, color=MUTED)
        self.fig.text(0.93, 0.025, str(self.number), fontsize=7.5, color=MUTED, ha="right")
        self.pdf.savefig(self.fig)
        if Page.png_dir:
            self.fig.savefig(Page.png_dir / f"page-{self.number}.png", dpi=110)
        plt.close(self.fig)


def pct(value) -> str:
    return f"{value * 100:.0f}%"


def ci(rate: dict) -> str:
    low, high = rate["ci95"]
    return f"{pct(rate['value'])} ({pct(low)}-{pct(high)})"


def bars(ax, labels, series, names, colors, limit=1.0, fmt=pct):
    """Grouped bars with a 2px surface gap and direct value labels."""
    count = len(series)
    width = 0.8 / count
    for i, (values, name, color) in enumerate(zip(series, names, colors)):
        xs = [x + (i - (count - 1) / 2) * width for x in range(len(labels))]
        drawn = ax.bar(xs, values, width * 0.94, color=color, label=name, edgecolor=SURFACE, linewidth=1)
        for rect, value in zip(drawn, values):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + limit * 0.015, fmt(value),
                    ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, limit * 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v)))
    ax.grid(axis="y", color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)
    if count > 1:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 1.18), ncol=count)


def build(m: dict, output: Path, graded: dict | None = None) -> None:
    graph, rag, both = m["graph"], m["rag"], m["together"]
    grades = ["g3", "g4", "g5", "g6"]
    st = graph["structure"]
    best = rag["methods"]["hybrid|grade"]["all"]
    sec = both["sections_54"]
    con = both["concepts_g3"]
    with PdfPages(output) as pdf:
        # ---------------------------------------------------------------- 1. summary
        p = Page(pdf, 1)
        p.title("RAG and knowledge-graph evaluation",
                f"Egyptian primary maths, grades 3-6, term 1  |  {date.today():%d %B %Y}"
                + ("  |  section 4 graded by Qwen3-14B" if graded else "  |  no model calls"))
        p.heading("Verdict")
        p.write(
            f"- RAG works well when it knows the student's grade: the right lesson is in the top 4 for "
            f"{ci(best['hit'])} of 54 questions, with MRR {best['mrr']:.2f}. Without the grade filter this drops to "
            f"{pct(rag['methods']['hybrid|no_filter']['all']['hit']['value'])}, so the tutor must always pass the grade.\n"
            f"- The graph is structurally sound in every grade: valid, no cycles, every RAG section is linked to "
            f"concepts and skills. Nothing in it has been reviewed yet, so by design students see only names and "
            f"lesson links today.\n"
            + (f"- A model check (Qwen3-14B) found most descriptions correct ("
               f"{pct(min(graded['graph_accuracy'][g]['descriptions']['correct']['value'] for g in grades))}-"
               f"{pct(max(graded['graph_accuracy'][g]['descriptions']['correct']['value'] for g in grades))} by grade) and listed "
               f"{graded['sheets']['likely_wrong']} likely-wrong items for reviewers. It is too lenient on links (it passed every "
               f"link our own rules flag), so link accuracy still needs a teacher sample.\n"
               f"- Graded relevance: starting the graph from RAG's lessons gives the most on-topic context "
               f"(precision {graded['context_relevance']['graph_rag_sections']['context_precision']:.2f}, against "
               f"{graded['context_relevance']['rag']['context_precision']:.2f} for RAG chunks).\n" if graded else "")
            +
            f"- Alone, the graph finds the right lesson less often than RAG ({pct(sec['graph']['hit']['value'])} vs "
            f"{pct(sec['rag']['hit']['value'])}). Its value is what RAG cannot do: the lessons a student should learn "
            f"first. With unreviewed links, RAG + graph covers {pct(con['words_only']['learn_first_lessons_with_graph'])} of those "
            f"lessons, against {pct(con['words_only']['learn_first_lessons_rag_only'])} for RAG alone.\n"
            f"- In the default (approved-only) mode, the graph adds almost nothing yet: 0 prerequisites, because no "
            f"links are approved. Review is the step that unlocks it.\n"
            f"- Answer quality (RAGAS faithfulness, answer relevancy, factual correctness) is not measured: the "
            f"tutor does not generate answers yet.")
        p.heading("Headline numbers")
        rows = [
            ["RAG alone (hybrid, grade filter)", "Right lesson in top 4", ci(best["hit"]),
             f"MRR {best['mrr']:.2f}, nDCG {best['ndcg']:.2f}"],
            ["", "Context precision / recall (RAGAS, ID-based)", f"{pct(best['precision'])} / {pct(best['recall'])}",
             "per retrieved chunk / per correct lesson"],
            ["Graph alone, as a lesson finder", "Right lesson in top 4", ci(sec["graph"]["hit"]),
             f"MRR {sec['graph']['mrr']:.2f}"],
            ["Graph alone, grade 3 concept search", "Right concept first", ci(graph["search_g3"] and con["words_only"]["entry_hit_at_1"]),
             f"top 3: {pct(con['words_only']['entry_hit_at_3']['value'])}"],
            ["Together (unreviewed links shown)", "Lesson recall", f"{pct(sec['together_preview']['recall'])}",
             f"RAG alone {pct(sec['rag']['recall'])}; +{sec['together_preview']['extra_sections_per_question']:.1f} lessons/question"],
            ["", "Learn-first lessons included", pct(con["words_only"]["learn_first_lessons_with_graph"]),
             f"RAG alone {pct(con['words_only']['learn_first_lessons_rag_only'])}"],
            ["Together (default, approved only)", "Prerequisites returned", "0", "nothing approved yet"],
            ["Graph structure, all grades", "Valid, cycles, unlinked RAG lessons", "yes / 0 / 0",
             f"{sum(st[g]['concepts'] + st[g]['skills'] for g in grades)} concepts and skills"],
            ["Review backlog, all grades", "Items waiting", f"{sum(sum(st[g]['pending_review'].values()) for g in grades):,}",
             "0 approved descriptions or concept links"],
        ]
        p.table(["Part", "Metric", "Result (95% CI)", "Context"], rows, [0.27, 0.3, 0.18, 0.25], first_bold=True)
        p.write("95% intervals are Wilson intervals. With 52-54 questions they are wide (about +/-10 points), so "
                "differences smaller than that are not reliable.", size=8, color=MUTED)
        p.save()

        # ---------------------------------------------------------------- 2. method
        p = Page(pdf, 2)
        p.title("How it was measured")
        p.heading("Test sets")
        p.write(
            f"- 54 RAG questions (grade 3: 25, grade 4: 11, grade 5: 7, grade 6: 11). Each names the correct lesson "
            f"(grade 3, by lesson number) or PDF pages (grades 4-6). Pages were checked against the new sections: all "
            f"29 point at the intended lesson.\n"
            f"- 60 grade 3 graph questions: 52 on-topic, each with the accepted concept names and, for 32, the "
            f"concepts a student must know first; 8 off-topic questions that should find nothing.\n"
            f"- Index: {rag['index']['chunks']} chunks from {rag['index']['sections']} lessons in {rag['index']['books']} "
            f"books (median {rag['index']['median_words_per_chunk']:.0f} words), all-MiniLM-L6-v2 embeddings + BM25.\n"
            f"- Graphs: grade 3 final graph; grades 4-6 after the duplicate fixes and the prerequisite update.")
        p.heading("Metrics")
        defs = [
            ["Hit@k", "Share of questions with a correct lesson in the top k results."],
            ["MRR", "Mean of 1/rank of the first correct result (0 if none)."],
            ["nDCG@k", "Rank-weighted gain; rewards correct results near the top."],
            ["Context precision (RAGAS)", "ID-based: correct retrieved ids / retrieved ids. Here ids are lesson section ids."],
            ["Context recall (RAGAS)", "ID-based: correct ids retrieved / all correct ids for the question."],
            ["Entry hit@1 / @3", "The tutor's starting concept is an accepted answer (first / in top 3)."],
            ["Learn-first recall", "Share of 'know this first' groups found among prerequisites, or in the lessons sent to the tutor."],
            ["Structure", "Validity, cycles, isolated items, quote-backed links, prerequisite order, review backlog."],
        ]
        p.table(["Metric", "Definition"], defs, [0.27, 0.73], first_bold=True)
        p.write(
            "RAGAS has no knowledge-graph metric; its ID-based context metrics are the ones that fit a system that "
            "returns lesson ids and need no LLM. Graph quality uses standard knowledge-graph checks (accuracy, "
            "completeness, consistency) plus competency questions: can the graph answer 'what must a student know "
            "before X?'. GraphRAG papers mostly compare answers with LLM-judged win rates (comprehensiveness, "
            "diversity, empowerment); recent work shows those judges have position and length bias, so they are left "
            "for when the tutor generates answers.", size=8.5)
        p.heading("Not measured, and what each needs")
        missing = [
            ["Faithfulness (RAGAS)", "Tutor answers + a judge model", "Are the answer's claims supported by the context?"],
            ["Answer relevancy (RAGAS)", "Answers + judge model + embeddings", "Does the answer address the question?"],
            ["Factual correctness (RAGAS)", "Answers + reference answers + judge", "Claim-level precision/recall vs a reference."],
            ["Noise sensitivity (RAGAS)", "Answers + reference + judge", "Wrong claims caused by irrelevant context."],
            ["Graph accuracy", "Teachers reviewing a sample", "Share of items, descriptions, links that are correct."],
        ]
        p.table(["Metric", "Needs", "Question it answers"], missing, [0.27, 0.3, 0.43], first_bold=True)
        p.save()

        # ---------------------------------------------------------------- 3. graph alone
        p = Page(pdf, 3)
        p.title("1. The knowledge graph alone")
        p.heading("Structure and extraction")
        ex = graph["extraction"]
        rows = []
        for label, fn in [
            ("Lessons extracted", lambda g: f"{ex[g]['succeeded']}/{ex[g]['lessons']}"),
            ("Valid graph / cycles", lambda g: f"{'yes' if st[g]['valid'] else 'NO'} / {st[g]['cycles']}"),
            ("Concepts / skills", lambda g: f"{st[g]['concepts']} / {st[g]['skills']}"),
            ("Lessons with concepts", lambda g: f"{st[g]['lessons_with_concepts']}/{st[g]['lessons_with_text']}"),
            ("Concepts+skills per lesson", lambda g: f"{st[g]['concepts_skills_per_lesson']:.1f}"),
            ("Links between them", lambda g: f"{st[g]['links_between_concepts_skills']}"),
            ("Links per item / isolated items", lambda g: f"{st[g]['links_per_concept_skill']:.1f} / {st[g]['isolated_concepts_skills']}"),
            ("Links backed by a quote", lambda g: pct(st[g]["quoted_links"]["value"])),
            ("Prerequisites (across lessons)", lambda g: f"{st[g]['prerequisites']} ({st[g]['prerequisites_across_lessons']})"),
            ("Prerequisites against lesson order", lambda g: f"{st[g]['prerequisites_against_lesson_order']}"),
            ("Prerequisites with a weak reason", lambda g: f"{st[g]['prerequisites_weak_reason']}"),
            ("Extraction warnings (lessons)", lambda g: f"{ex[g]['warnings']} ({ex[g]['lessons_with_warnings']})"),
        ]:
            rows.append([label, *[fn(g) for g in grades]])
        p.table(["", "Grade 3", "Grade 4", "Grade 5", "Grade 6"], rows, [0.36, 0.16, 0.16, 0.16, 0.16], first_bold=True)
        p.heading("Review backlog: nothing is approved yet")
        ax = p.chart(0.17)
        kinds = [("duplicate_pairs", "Duplicate pairs"), ("descriptions", "Descriptions"), ("links", "Links")]
        bars(ax, ["Grade 3", "Grade 4", "Grade 5", "Grade 6"],
             [[st[g]["pending_review"][k] for g in grades] for k, _ in kinds], [n for _, n in kinds],
             [BLUE, ORANGE, AQUA], limit=max(st[g]["pending_review"]["links"] for g in grades), fmt=lambda v: f"{v:,.0f}")
        p.write("Grade 3 has more items per lesson than grades 4-6 (6.4 vs 3.9-5.1): it was extracted with "
                "an earlier prompt, before near-duplicates were discouraged, and has not been rebuilt with the "
                "later fixes. It also has the most prerequisites against lesson order (28).", size=8.5)
        p.save()

        p = Page(pdf, 4)
        p.title("1. The knowledge graph alone (continued)")
        p.heading("Grade 3 competency questions: finding the right concept")
        s3 = graph["search_g3"]["search"]
        rows = [[name.replace("_", " "), str(v["questions"]), pct(v["hit_at_1"]), pct(v["hit_at_3"]), pct(v["hit_at_5"]),
                 f"{v['mrr']:.2f}", str(v["nothing_found"])] for name, v in s3.items()]
        p.table(["Question type", "n", "Hit@1", "Hit@3", "Hit@5", "MRR", "Nothing found"], rows,
                [0.26, 0.08, 0.12, 0.12, 0.12, 0.12, 0.18], first_bold=True)
        off = graph["search_g3"]["off_topic"]
        p.write(f"Questions that use the lesson's words work ({pct(s3['names_topic']['hit_at_1'])} first). Everyday wording "
                f"('I have 23 sweets...') and bare sums ('what is 345 + 278') mostly fail: search matches names only, "
                f"and descriptions are hidden until approved. Off-topic questions correctly found nothing in "
                f"{off['correctly_empty']} of {off['questions']}.", size=8.5)
        p.heading("Learning paths: are the 'know this first' concepts among the prerequisites?")
        lf = graph["search_g3"]["learn_first"]
        rows = []
        for mode, label in (("approved_only", "Default (approved only)"), ("with_unreviewed", "Preview (unreviewed shown)")):
            for start, slabel in (("from_best_node", "from the right concept"), ("from_question", "from the question")):
                v = lf[mode][start]
                rows.append([label if start == "from_best_node" else "", slabel, pct(v["recall"]),
                             f"{v['no_prerequisites']}/{lf[mode]['questions']}", f"{v['average_returned']:.1f}"])
        p.table(["Mode", "Starting", "Recall", "No prerequisites", "Returned"], rows,
                [0.3, 0.27, 0.13, 0.17, 0.13], first_bold=True)
        p.write(f"Even starting from the right concept, unreviewed prerequisites recover {pct(lf['with_unreviewed']['from_best_node']['recall'])} "
                f"of what a teacher listed. That is the most today's unreviewed links can give; the default mode returns none.", size=8.5)
        p.heading("The graph as a lesson finder (54 RAG questions)")
        ax = p.chart(0.16)
        bars(ax, ["Hit@4", "MRR", "Recall", "Precision"],
             [[sec[k]["hit"]["value"], sec[k]["mrr"], sec[k]["recall"], sec[k]["precision"]] for k in ("rag", "graph")],
             ["RAG alone", "Graph alone"], [BLUE, ORANGE])
        p.save()

        # ---------------------------------------------------------------- 4. RAG alone
        p = Page(pdf, 5)
        p.title("2. RAG alone")
        p.heading("All 54 questions, top 4 chunks")
        rows = []
        for method in ("dense", "bm25", "hybrid"):
            for flt, label in (("no_filter", "no"), ("grade", "yes")):
                v = rag["methods"][f"{method}|{flt}"]["all"]
                lat = rag["latency_ms"][f"{method}|{flt}"]
                rows.append([method if flt == "no_filter" else "", label, ci(v["hit"]), f"{v['mrr']:.2f}",
                             f"{v['ndcg']:.2f}", pct(v["precision"]), pct(v["recall"]), f"{lat['median']:.0f} ms"])
        p.table(["Search", "Grade filter", "Hit@4 (95% CI)", "MRR", "nDCG", "Precision", "Recall", "Median time"],
                rows, [0.1, 0.11, 0.22, 0.09, 0.09, 0.12, 0.1, 0.17], first_bold=True)
        p.write("Precision and recall are RAGAS's ID-based context metrics with lesson ids. Precision counts each of the "
                "4 chunks, so a question with one correct lesson can reach 100% only if all 4 chunks come from it.", size=8, color=MUTED)
        p.heading("Hit@k: how many results the tutor needs (grade filter on)")
        ax = p.chart(0.19, legend_above=False)
        ks = list(range(1, 11))
        for method, color in (("dense", BLUE), ("bm25", ORANGE), ("hybrid", AQUA)):
            values = rag["hit_at_k_curve"][method]
            ax.plot(ks, values, color=color, linewidth=2, marker="o", markersize=4, label=method)
            ax.text(10.15, values[-1], f"{method} {pct(values[-1])}", fontsize=7.5, va="center", color=INK)
        ax.set_xticks(ks)
        ax.set_xlabel("k (chunks returned)")
        ax.set_ylim(0.5, 1.02)
        ax.set_xlim(0.7, 11.6)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: pct(v)))
        ax.grid(axis="y", color=RULE, linewidth=0.5)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        p.heading("By grade (hit@4)")
        ax = p.chart(0.16)
        bars(ax, ["Grade 3", "Grade 4", "Grade 5", "Grade 6"],
             [[rag["methods"][f"hybrid|{f}"][g]["hit"]["value"] for g in grades] for f in ("no_filter", "grade")],
             ["Hybrid, no filter", "Hybrid, grade filter"], [BLUE, ORANGE])
        p.write("Dense search alone scores slightly higher than hybrid (94% vs 91%), within the margin of error. "
                "Without the filter, grade 3 questions lose most: grades 4-6 teach the same topics with different wording.", size=8.5)
        p.save()

        # ---------------------------------------------------------------- 5. together
        p = Page(pdf, 6)
        p.title("3. RAG and the graph together",
                "RAG finds the lessons; their section ids select the graph's concepts, prerequisites and their lessons.")
        p.heading("Linking: every RAG lesson reaches the graph")
        rows = [[g.replace("g", "Grade "), str(v["rag_sections"]), str(v["in_graph"]), str(v["with_concepts"])]
                for g, v in both["linking"].items()]
        p.table(["", "RAG lessons", "In the graph", "With concepts/skills"], rows, [0.25, 0.25, 0.25, 0.25], first_bold=True)
        p.heading("Lessons sent to the tutor (54 questions)")
        rows = []
        for key, label in (("rag", "RAG alone"), ("graph", "Graph alone"), ("together_approved_only", "Together, default"),
                           ("together_preview", "Together, unreviewed shown")):
            v = sec[key]
            rows.append([label, ci(v["hit"]), pct(v["recall"]), pct(v["precision"]), f"{v['returned']:.1f}",
                         f"{v.get('prerequisites_per_question', 0):.1f}"])
        p.table(["", "Any correct lesson", "Recall", "Precision", "Lessons", "Prerequisites"], rows,
                [0.28, 0.2, 0.12, 0.13, 0.12, 0.15], first_bold=True)
        ax = p.chart(0.12)
        keys = ("rag", "together_approved_only", "together_preview")
        bars(ax, ["Lesson recall", "Precision"], [[sec[k]["recall"], sec[k]["precision"]] for k in keys],
             ["RAG alone", "Together, default", "Together, unreviewed"], [BLUE, ORANGE, AQUA])
        p.write("Adding the graph raises recall a little (85% to 90%) and lowers precision, as expected: the extra lessons "
                "are mostly prerequisite lessons, which the correct-lesson labels don't count as correct. The next table "
                "measures them directly.", size=8.5)
        p.heading("Grade 3: starting concept and learning path (52 questions)")
        p.write("Unreviewed links shown, as in a preview.", size=8, color=MUTED)
        w, r = con["words_only"], con["from_rag_sections"]
        rows = [
            ["Starting concept is right (first)", ci(w["entry_hit_at_1"]), ci(r["entry_hit_at_1"])],
            ["Starting concept in top 3", ci(w["entry_hit_at_3"]), ci(r["entry_hit_at_3"])],
            ["'Know first' concepts among prerequisites", pct(w["learn_first_concepts_found"]), pct(r["learn_first_concepts_found"])],
            ["'Know first' lessons: RAG lessons only", pct(w["learn_first_lessons_rag_only"]), pct(r["learn_first_lessons_rag_only"])],
            ["'Know first' lessons: RAG + graph lessons", pct(w["learn_first_lessons_with_graph"]), pct(r["learn_first_lessons_with_graph"])],
        ]
        p.table(["", "Graph starts from words", "Graph starts from RAG lessons"], rows, [0.44, 0.28, 0.28], first_bold=True)
        p.write("Starting from RAG's lessons does not pick better concepts than word search (40% vs 44% first, within the "
                "margin), but it finds more of the 'know first' concepts (47% vs 38%). Both ways, the graph adds lessons "
                "a student should review first that RAG alone misses.", size=8.5)
        p.save()

        # ---------------------------------------------------------------- 6. graded by a model
        number = 7
        if graded:
            p = Page(pdf, number)
            number += 1
            ga, cr, gc = graded["graph_accuracy"], graded["context_relevance"], graded["grader_check"]
            p.title("4. Checks graded by a model",
                    f"Qwen3-14B read each item and gave a reason and a verdict: {graded['coverage']['answered']:,} of "
                    f"{graded['coverage']['jobs']:,} answered.")
            flagged = gc["flagged_links_called_wrong"]
            known = gc["known_wrong_descriptions_caught"]
            p.heading("Can the grader be trusted?")
            rows = [
                ["Chunks from the labelled lesson called relevant", pct(gc["rag_gold_called_relevant"]["value"]), "should be high"],
                ["Other chunks called relevant", pct(gc["rag_other_called_relevant"]["value"]), "should be low"],
                *[[f"Links our rules flagged ({flag}) called wrong", f"{v['wrong']}/{v['n']}", "should be most"]
                  for flag, v in flagged.items()],
                ["Known-wrong descriptions caught (grade 5 decimal rules)", f"{known['caught']}/{known['n']}", "should be all"],
            ]
            p.table(["Check", "Result", "Expected"], rows, [0.62, 0.16, 0.22], first_bold=True)
            p.write("It separates relevant from irrelevant text well, and catches most wrong descriptions. But it called "
                    "every flagged link correct and was never unsure: the same model built the graph, and it goes easy on its "
                    "own links. So the link numbers below are an upper limit, not an accuracy; the description and relevance "
                    "numbers are more trustworthy. A teacher checking the blind sample (data/eval/grading/teacher-check.csv) "
                    "will measure this properly.", size=8.5)
            p.heading("Graph: share judged correct (95% CI)")
            rows = []
            for label, key in (("All links", "links"), ("Prerequisites", "prerequisites"), ("Other links", "other_links"),
                               ("Descriptions", "descriptions")):
                rows.append([label, *[ci(ga[g][key]["correct"]) for g in grades]])
            rows.append(["Links judged wrong", *[pct(ga[g]["links"]["wrong"]["value"]) for g in grades]])
            rows.append(["Descriptions judged wrong", *[pct(ga[g]["descriptions"]["wrong"]["value"]) for g in grades]])
            rows.append(["Model-suggested links correct", *[pct(ga[g]["suggested_links_correct"]["value"]) for g in grades]])
            rows.append(["Quote-backed links correct", *[pct(ga[g]["quoted_links_correct"]["value"]) for g in grades]])
            p.table(["", "Grade 3", "Grade 4", "Grade 5", "Grade 6"], rows, [0.28, 0.18, 0.18, 0.18, 0.18], first_bold=True)
            ax = p.chart(0.12)
            bars(ax, ["Grade 3", "Grade 4", "Grade 5", "Grade 6"],
                 [[ga[g][k]["correct"]["value"] for g in grades] for k in ("prerequisites", "other_links", "descriptions")],
                 ["Prerequisites", "Other links", "Descriptions"], [BLUE, ORANGE, AQUA])
            p.save()
            p = Page(pdf, number)
            number += 1
            p.title("4. Checks graded by a model (continued)")
            p.heading("Context relevance: is what was retrieved useful for the question?")
            rows = []
            for key, label in (("rag", "RAG chunks (top 4)"), ("graph_words", "Graph concepts, from words"),
                               ("graph_rag_sections", "Graph concepts, from RAG lessons")):
                v = cr[key]
                rows.append([label, f"{pct(v['any_relevant'])} ({pct(v['any_relevant_ci95'][0])}-{pct(v['any_relevant_ci95'][1])})",
                             pct(v["share_relevant"]), pct(v["share_relevant_or_partly"]), f"{v['context_precision']:.2f}"])
            rows.append(["RAG + graph together", pct(cr["together_any_relevant"]), "", "", ""])
            p.table(["", "Any relevant item", "Relevant", "Relevant or partly", "Context precision"], rows,
                    [0.32, 0.2, 0.13, 0.18, 0.17], first_bold=True)
            p.write("Context precision is RAGAS's rank-weighted formula using the model's 'relevant' verdicts. Starting the graph "
                    "from RAG's lessons gives the most relevant context. RAG chunks are text passages and graph concepts are "
                    "single named items, so their shares are not directly comparable. Together, at least one item is relevant "
                    f"for {pct(cr['together_any_relevant'])} of questions.", size=8, color=MUTED)
            p.save()

        # ---------------------------------------------------------------- 7. next
        p = Page(pdf, number)
        p.title("What to do next")
        p.write(
            "- Review the graph. Nothing is approved, so the default tutor gets no prerequisites. Start with "
            "data/eval/grading/likely-wrong.csv, grade 5's decimal descriptions and the 35 prerequisites flagged as "
            "'related, not needed first'.\n"
            "- Have a teacher fill in data/eval/grading/teacher-check.csv (47 items, the model's verdicts hidden). "
            "Comparing the two gives the grader's real accuracy and agreement (kappa).\n"
            "- For graph accuracy itself, about 50 links and 50 descriptions per grade checked by a teacher give "
            "accuracy to within roughly +/-14 points.\n"
            "- Always pass the grade to RAG: it is worth about 11 points of hit@4.\n"
            "- Improve graph search for everyday wording: once descriptions are approved, search can use them again "
            "(on grade 3 that was worth about 2 questions in 52). Starting from RAG's lessons is the other route, but on grade 3 it did not yet beat word search.\n"
            "- Grow the test sets. 54 and 52 questions give intervals of about +/-10 points; 150+ questions per set, "
            "spread over all four grades and written by teachers, would make comparisons trustworthy.\n"
            "- When the tutor generates answers, add RAGAS faithfulness and answer relevancy (and factual correctness "
            "against teacher reference answers), using the project's LLM judge setup with a local Ollama model or a "
            "Kaggle GPU. Compare RAG-only and RAG+graph answers on the same questions, in both orders, to avoid the "
            "position bias reported for GraphRAG win-rate evaluations.\n"
            "- Re-run this report after each change: py -3.11 -m ai.eval_report.metrics, then ai.eval_report.report.")
        p.heading("Sources")
        p.write(
            "- RAGAS metrics documentation: docs.ragas.io/en/stable/concepts/metrics/available_metrics/ (context "
            "precision, context recall, ID-based variants, faithfulness, response relevancy, factual correctness, "
            "noise sensitivity). ragas 0.4.4 on PyPI.\n"
            "- NVIDIA NeMo RAG metrics: docs.nvidia.com/nemo-platform/latest/documentation/evaluate-models/metrics/rag-metrics\n"
            "- GraphRAG evaluation bias: 'How Significant Are the Real Performance Gains? An Unbiased Evaluation "
            "Framework for GraphRAG', arXiv 2506.06331.\n"
            "- Knowledge-graph quality: 'Structural Quality Metrics to Evaluate Knowledge Graphs', arXiv 2211.10011; "
            "'Knowledge Graph Quality Evaluation under Incomplete Information', arXiv 2212.00994.", size=8.5)
        p.heading("Data behind this report")
        p.write(f"data/eval/metrics.json (computed in {m['seconds']:.0f} s on this computer, no model calls)."
                + (" data/eval/graded.json: Qwen3-14B verdicts from a Kaggle GPU run (prompts and answers in "
                   "data/eval/grading/)." if graded else ""), size=8.5, color=MUTED)
        p.save()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write the evaluation PDF.")
    parser.add_argument("--metrics", type=Path, default=REPO / "data" / "eval" / "metrics.json")
    parser.add_argument("--output", type=Path, default=REPO / "data" / "eval" / "rag-graph-evaluation.pdf")
    parser.add_argument("--png-dir", type=Path, help="Also save every page as a PNG here")
    parser.add_argument("--graded", type=Path, default=REPO / "data" / "eval" / "graded.json",
                        help="Model-graded results; the page is left out if the file is missing")
    args = parser.parse_args(argv)
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
        Page.png_dir = args.png_dir
    graded = json.loads(args.graded.read_text(encoding="utf-8")) if args.graded.is_file() else None
    build(json.loads(args.metrics.read_text(encoding="utf-8")), args.output, graded)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
