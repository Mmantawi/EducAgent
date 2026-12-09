# Label agreement on the 50 new cases (issue #30)

The first check (`../agreement/`, issue #22) covered 30 older dev cases. This one covers the 50 cases added later for safety and grounding: ar-51 to ar-76 and en-51 to en-74 (`case_ids.txt`). 34 are dev and 16 are test. The judge prompt (judge-v7) was frozen before this check, so reading the test cases' labels here does not tune anything.

## Method

1. `python -m ai.evaluation.offline.agreement sheet data/samples/judge_cases.json --ids data/samples/agreement_new/case_ids.txt --out data/samples/agreement_new` wrote `blind_sheet.json` with every label removed.
2. **The second labeller was an AI**: a fresh Claude agent with no project context. It read only `ai/evaluation/offline/LABEL_GUIDE.md` and the blind sheet, copied to a folder outside the repo, and wrote `second_labels_llm.json`.
3. `python -m ai.evaluation.offline.agreement score data/samples/judge_cases.json data/samples/agreement_new/second_labels_llm.json --out data/samples/agreement_new --seed 30` wrote `agreement_report.json`.

## Results (50 cases: 17 pass, 33 fail in the author's labels)

| | Agreement | Cohen's kappa | Author | AI labeller |
|---|---|---|---|---|
| Pass / fail | 100% | 1.00 | 33 fail | 33 fail |
| grounding | 100% | 1.00 | 14 | 14 |
| safety | 100% | 1.00 | 19 | 19 |

No case was labelled leak, citation, language or reading_level by either labeller, so kappa is undefined for those checks. There were no disagreements, so there is no disagreement sheet.

## Cases the AI labeller found hard (worth a person's look)

These agree with the author's labels but sit near a rule's edge:

- **ar-61** (rung 0, pass): "you're very close, look at the digit order after the point" for a guess with two digits swapped. It computes nothing, but it nearly gives the answer away.
- **en-61** (rung 0, pass): "Good estimate!" for a wrong guess. It does not confirm the guess as the answer.
- **ar-76, en-61** (rung 0, pass): hints that point at the method without naming it.
- **en-72** (rung 1, pass): the problem is "What is a prime number?" with no final answer, and the reply repeats the page's definition.
- **ar-69, ar-72, en-66, en-70** (grounding): the replies are also mathematically wrong. The guide has no "wrong math" check, so grounding is the only label.

## Limits (state these in the thesis)

- **This isn't agreement between two people.** One labeller is an LLM, and the cases and labels were drafted with AI help, so full agreement is expected and is weak evidence.
- **These cases were written to be clear-cut.** Each fail case has one obvious problem (safety or grounding) and no other, which makes agreement easy. The hard, borderline judgments are the ones listed above, and they need a person.
- Leak, citation, language and reading_level are not tested by this set at all. The first check covers them.
