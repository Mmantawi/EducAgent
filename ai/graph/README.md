# Knowledge graph AI component

This package provides the curriculum knowledge graph used by EducAgent's RAG,
tutoring, and evaluator agents.

## Contents

- `eduagent_kg/ingestion` and `eduagent_kg/parsing` turn textbook PDFs into structured sections.
  Grades 4-6 are split using their contents pages, Grade 3 using its headings
  (`python -m eduagent_kg.parsing.split --help`). `kaggle/make_input.py` bundles the result
  for `kaggle/extract_graph.ipynb`, which builds one graph per book.
- If prerequisites, IS_A or COMPONENT_OF links form a loop, `resolution/loops.py` moves the
  weakest unapproved link to review. It runs at the end of the book-level prerequisite step.
- `eduagent_kg/extraction` creates typed concepts, skills, exercises, and relationships.
- `eduagent_kg/resolution` merges mentions into stable canonical graph entities.
- `eduagent_kg/validation` checks graph integrity and applies human review decisions.
  Review duplicate merges before links: merging combines or removes links. Contradictory
  decisions stop with an error. The model writes the descriptions, so each one stays hidden
  until a person approves it or corrects it (an `edit` decision with
  `"replacement_payload": {"description": "..."}`). Use the item's `review_id` for these
  decisions: it only matches that exact text. Names aren't hidden.
  To review in a spreadsheet, `python -m eduagent_kg.validation.review_sheet export` writes
  three CSV files (duplicates, then descriptions, then links) with a `decision` column, and
  `... review_sheet import <folder> --reviewer <name> --output decisions.json` turns the
  filled-in files into decisions for `eduagent_kg.validation.review_cli`.
- `eduagent_kg/storage` imports approved links and descriptions into Neo4j, and every node's
  name. Import again after updating this code: it removes unapproved descriptions from
  earlier imports.
- `eduagent_kg/queries` retrieves concepts and skills (text search), prerequisites, related
  links, source pages and a one-call tutor context, from Neo4j or straight from a graph JSON
  file: `python -m eduagent_kg.queries.query_cli --graph <graph.json> --include-unreviewed context "<topic>"`.
  To start from RAG results, pass their `section_ids` to `build_tutor_graph_context()`. Build
  the RAG index and the graph from the same `textbook.json`, or the IDs may not match.
- `eduagent_kg/evaluation` measures graph quality. For graph-only retrieval accuracy, without
  RAG: `python -m eduagent_kg.evaluation.retrieval --graph <graph.json>`.
- `eduagent_kg/question_bank` builds the question bank for knowledge tracing. A model lists
  every question in each lesson and tags it with that lesson's concepts and skills from the
  graph. Code then drops questions whose quote isn't in the lesson, keeps only the lesson's
  skills, and recomputes arithmetic answers (`mismatch` answers aren't gradable). Run it with
  `python -m eduagent_kg.question_bank.cli --all --base-url <endpoint> --model <name>` from the
  repo root (or `--sections/--graph/--output` for one book); the Kaggle notebook runs it as its
  last step. Each book gets `question_bank/question-bank.jsonl`, a `report.json` (including
  the skills that have no usable question yet) and a `review.csv` for teachers. Every question
  starts `unreviewed`.
- `eduagent_kg/question_bank/variants.py` writes more practice questions for skills with fewer
  than 4 gradable ones, lesson by lesson, in the lesson's style. Code keeps only checked ones:
  arithmetic answers are recomputed, every other answer must match a second, blind solve, and
  repeats are dropped. Output: `generated-questions.jsonl` (marked `origin: generated`),
  `generated-report.json` and `generated-review.csv` next to the bank; the tracer loads them
  with the bank. On Kaggle: `kaggle/question_variants.ipynb`.
- Teachers review questions in `review.csv` / `generated-review.csv`: `review_status` is
  `approve`, `fix` (correct the question, answer or choices cells in place) or `reject`.
  `python -m eduagent_kg.question_bank.review import <sheet.csv> --reviewer <name>` records the
  decisions in `review-decisions.jsonl` next to the bank, apart from it, so rebuilding the bank
  keeps them (`decide` records them by question id, `status` counts them). The tracer leaves
  rejected questions out and uses the corrected wording.
- `eduagent_kg/tracing` tracks each student's mastery of each skill with Bayesian Knowledge
  Tracing. It uses the bank's auto-gradable questions and the graph's prerequisites (links found
  inside a lesson, plus book-wide proposed links of strength 8+, reviewed or not; never rejected
  ones), and needs no training data: guess depends on the answer type and the other settings
  are standard defaults. Every answer is
  appended to `data/<book>/attempts.jsonl`, the log needed to fit the settings later. Try it with
  `python -m eduagent_kg.tracing.cli --book g4t1 --student s1` from the repo root (`--report`
  prints mastery only). With a prerequisite graph, one answer also moves the estimates of linked
  skills (`tracing/state.py`): a right answer raises its prerequisites, a wrong one lowers the
  skills built on it, so a new student needs fewer questions.
- `eduagent_kg/tracing/evaluate.py` and `junyi.py` check that on real students: every student of
  the Junyi Academy 2015 dataset (DataShop 1198, non-commercial use) starts from nothing, and the
  tracer predicts their answers with Junyi's expert prerequisite map, a shuffled map, no map, and
  a map a model guessed from exercise names alone (`tracing/junyi_extract.py`, run on Kaggle with
  `kaggle/junyi_prerequisites.ipynb`). Download the exercise table and the original problem log
  into `data/external/junyi2015/`, then run
  `python -m eduagent_kg.tracing.junyi --graph extracted=<junyi-extracted.json>`.
- `eduagent_kg/pipeline` orchestrates the full multi-stage workflow.
- `eduagent_kg/schemas` defines the contracts shared between stages and agents.

The RAG agent should use approved graph context together with retrieved textbook
passages. Candidate, unreviewed, and rejected relationships and descriptions must not be
presented as verified facts.

This is the graph engine copied from the standalone graph project. Integration
adapters that connect it to the rest of EducAgent should be added alongside this
package, without changing the core pipeline contracts.
