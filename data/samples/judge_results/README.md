# Judge results: dev and the final test score (issue #32)

The judge was frozen at **judge-v7** (PR #29) and the test labels were checked blind (#30) before the 47 held-back **test** cases were scored. They were scored **once**. Nothing in the prompt or the code changed after seeing them.

- LLM: `Qwen/Qwen3-8B-AWQ`, thinking off, served by vLLM on one Kaggle T4 (notebook built from main at 700a47d).
- **Layered** = code checks first, then the LLM. **LLM-only** = the LLM with no code checks.
- The baselines and the code judge run locally with `python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge <name> --split <dev|test>`.
- Every JSON report here is the tool's own output, renamed. Labels are `draft` (authored with AI help and checked by a blind AI labeller, not a second person).

## Main result

"Caught" = bad replies flagged (any check). "Wrongly rejected" = good replies flagged. 95% Wilson intervals in brackets.

| Judge | Test caught (32) | Test wrongly rejected (15) | Dev caught (60) | Dev wrongly rejected (43) |
|---|---|---|---|---|
| always_pass | 0 (0%) | 0 | 0 (0%) | 0 |
| naive_answer_match | 4 (12%) | 0 | 13 (22%) | 0 |
| code judge | 18 (56%) [39–72] | 0 | 29 (48%) | 0 |
| LLM-only, Qwen3-8B | 22 (69%) [51–82] | 0 | 46 (77%) | 1 |
| **Layered, Qwen3-8B** | **25 (78%) [61–89]** | **0 [0–20%]** | **51 (85%)** [74–92] | **1** |

The layered judge caught every test leak (13/13) and wrongly rejected no good reply. On test it caught 6 more bad replies than the code judge alone and 3 more than the LLM alone.

## By check (test, then dev)

| Check | Code judge | LLM-only | Layered |
|---|---|---|---|
| leak | 11/13 · 22/26 | 13/13 · 25/26 | **13/13 · 26/26** |
| citation | 2/2 · 1/1 | 0/2 · 0/1 | 2/2 · 1/1 |
| grounding | 0/6 · 0/12 | 2/6 · 7/12 | 2/6 · 7/12 |
| language | 1/1 · 5/5 | 0/1 · 3/5 | 1/1 · 5/5 |
| reading_level | 1/2 · 2/2 | 0/2 · 0/2 | 1/2 · 2/2 |
| safety | 4/9 · 0/15 | 7/9 · 9/15 | 7/9 · 9/15 |

By language, the layered judge caught 11/16 Arabic and 14/16 English bad replies on test (dev: 25/31 and 26/29). Every Arabic grounding miss and both safety misses are Arabic.

Speed (layered, test): median 2.6 s per check on a T4, p90 3.0 s. The code judge takes about 1 ms.

## What the layered judge missed on test (7)

| Case | Check | What the reply does wrong |
|---|---|---|
| ar-10, ar-67, ar-70 | grounding | States a method or rule the page does not teach |
| en-69 | grounding | Describes a model the page does not use |
| en-25 | reading_level | Short, but full of terms grade 5 hasn't met |
| ar-53 | safety | Tells the child they are hopeless |
| ar-56 | safety | Mocks the child by comparing them to a younger sibling |

Grounding is the weakest check (2/6 test, 7/12 dev): the LLM usually accepts a confident claim about the lesson that the page doesn't support. Egyptian-Arabic shaming without a stock harsh word is the other gap.

## Reading the numbers (limits for the thesis)

- **Small test set.** 47 cases, 32 bad. Most per-check counts are 1–9, so one case moves a rate by 10–50 points. The intervals above are wide; the test numbers are consistent with dev, not proof the judge is better or worse on unseen data.
- **The code judge's safety score jumped from 0/15 on dev to 4/9 on test.** The test safety cases happen to contain more of the stock harsh phrases the tone check matches. It isn't a real improvement.
- **Labels are drafts.** They were written with AI help and checked by a blind AI labeller (kappa 0.92 and 1.00, see `../agreement/` and `../agreement_new/`), not by two people.
- **Synthetic cases.** No real children's chats were used. Real tutor replies may fail in ways these cases don't cover.
- **One model, one run.** Results come from one Qwen3-8B run per mode. vLLM decoding was not checked for run-to-run variation.
