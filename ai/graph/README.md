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
- `eduagent_kg/pipeline` orchestrates the full multi-stage workflow.
- `eduagent_kg/schemas` defines the contracts shared between stages and agents.

The RAG agent should use approved graph context together with retrieved textbook
passages. Candidate, unreviewed, and rejected relationships and descriptions must not be
presented as verified facts.

This is the graph engine copied from the standalone graph project. Integration
adapters that connect it to the rest of EducAgent should be added alongside this
package, without changing the core pipeline contracts.
