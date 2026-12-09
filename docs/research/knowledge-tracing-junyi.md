# Does a model-made prerequisite map help knowledge tracing? (Junyi Academy check)

EducAgent builds its prerequisite graph with a model, from textbooks, with no expert drawing it.
The knowledge tracer (`ai/graph/eduagent_kg/tracing`) uses that graph from a student's first
answer: a right answer raises the skill's prerequisites, a wrong one lowers the skills built on it.
This check asks whether that works on real students, and whether a model-made map is as good as
an expert's.

## Setup

- **Data:** Junyi Academy 2015 (Chang, Hsu & Chen, EDM 2015; DataShop dataset 1198,
  non-commercial use only). 837 math exercises, each treated as one skill, with a prerequisite
  map drawn by Junyi's experts (981 links between listed exercises). 10% of students, sampled at
  random: 17,469 students, 1,080,127 answers, first 200 answers per student.
- **New students:** every student starts from nothing. Before each answer the tracer predicts the
  chance it is right, then sees the answer. Same default settings for every map (prior 0.25,
  learn 0.15, guess 0.10, slip 0.10; evidence shared at 0.5 / 0.15 per link, halved per extra
  link), fixed before any Junyi run and not tuned.
- **Maps compared:**
  - no map;
  - Junyi's expert map;
  - the expert map shuffled (same number of links, random exercises), to check that a gain
    comes from the right links;
  - a model map: Qwen3-14B (the model the textbook graphs were built with) read only the exercise
    names, topics and areas, never Junyi's map. It used the same rules as the book-level
    prerequisite pass and kept 1,377 links.
- **Score:** AUC of the predictions (0.5 = coin flip, 1.0 = perfect). "New skill" is a student's
  first answer on each exercise. Without a map every such prediction is the same, so this is
  where a map can help most.

## Results

| Map | First 10 answers | First 50 | **New skill** | All answers |
|---|---|---|---|---|
| No map | 0.714 | 0.728 | 0.500 | 0.710 |
| Expert map | 0.717 | 0.734 | **0.603** | 0.717 |
| Shuffled expert map | 0.714 | 0.728 | 0.501 | 0.709 |
| Model map (Qwen3-14B) | 0.715 | 0.730 | **0.583** | 0.712 |

- **A prerequisite map helps new students.** On new skills it lifts AUC from a coin flip to 0.60.
  The shuffled map gives nothing, so the gain comes from the right links, not from having links.
- **The model map gets most of the way.** On new skills it gets about 80% of the expert map's
  gain (0.583 against 0.603). Over all answers it gets about a third of the gain, because most
  answers are repeats of a skill the student has already practised.
- **The differences are real.** A 95% interval from resampling students (200 rounds): the model map
  beats no map by 0.080 to 0.087 on new skills; the expert map beats the model map by 0.017 to
  0.022.

How the model map lines up with the expert map:

| | Expert map | Model map |
|---|---|---|
| Links | 981 | 1,377 |
| Same link as the expert | | 216 (22% of the expert's links) |
| Within two expert links | | 446 |
| People's rating of linked pairs (1-9, "is one a prerequisite of the other") | 5.78 | 6.42 |
| People's rating of links only the model drew (88 rated pairs) | | 5.99 |
| People's rating of pairs neither map links | 3.93 | |

The model rarely draws the exact link the expert drew. But people rated the links that only the
model drew about as highly as the expert's own links, so many of the "misses" are other
reasonable prerequisites, not mistakes.

## Limits

- **Junyi's own map shaped the order students worked in.** Junyi suggested exercises from the
  expert map (the log's `suggested` column), which may favour the expert map in this test.
- **The settings are defaults.** Fitting them, or the sharing weights, on part of the data would
  likely raise every map's score; it was left out so no map gets tuned to the test.
- **The model saw clean English exercise names** grouped by topic, which is close to, but not the
  same as, lesson and unit titles in a textbook.
- One model (Qwen3-14B, 4-bit), one run, about 30 minutes on Kaggle's 2x T4.

## Reproduce

From the repository root, with the DataShop files in `data/external/junyi2015/`:

    python ai/graph/kaggle/make_input.py --junyi        # then run kaggle/junyi_prerequisites.ipynb
    python -m eduagent_kg.tracing.junyi --graph "model map=data/external/junyi2015/extracted/junyi-extracted.json"

(`PYTHONPATH=ai/graph`). The first run samples students into `sequences.jsonl` (about 6 minutes);
later runs reuse it. Results go to `data/external/junyi2015/results.json`.
