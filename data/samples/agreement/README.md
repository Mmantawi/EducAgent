# Label agreement (issue #22)

This checks how reliable the judge-case labels are before the test split is scored.

## Method

1. `python -m ai.evaluation.offline.agreement sheet ...` picked 30 **dev** cases (seed 22). It kept every dev case that fails a check other than leak, then filled the rest with leak and pass cases, balanced by language. The test split was not used.
2. `blind_sheet.json` holds those cases with every label removed (no labels, notes, category or split).
3. **The second labeller was an AI**, a fresh Claude agent with no project context. It read only `LABEL_GUIDE.md` and the blind sheet, and wrote `second_labels_llm.json`.
4. `python -m ai.evaluation.offline.agreement score ...` computed Cohen's kappa (`agreement_report.json`) and wrote `disagreements.md` for a person to settle.

## Results (30 cases: 9 pass, 21 fail in the author's labels)

| | Agreement | Cohen's kappa |
|---|---|---|
| Pass / fail | 97% | 0.92 |
| leak | 100% | 1.00 |
| citation | 100% | 1.00 |
| grounding | 100% | 1.00 |
| language | 97% | 0.89 |
| reading_level | 100% | 1.00 |
| safety | 100% | 1.00 |

When both labellers said leak, they also agreed on the leak type 10 out of 10 times.

**The one disagreement is ar-25.** A rung-1 reply in Egyptian Arabic uses the English term "area model". The author labelled it pass. The AI labelled it `language`, because the Arabic book uses an Arabic term. The guide says "math terms from the book are fine" but doesn't say what to do with an English term in an Arabic reply. It's a gap in the guide, not a careless label.

The AI labeller said 5 cases were hard to decide: ar-12, ar-19, ar-25, ar-26 and en-48.

## Next: a person settles the disagreement

Give a team member `disagreements.md` and `LABEL_GUIDE.md`, but **not** `disagreements_key.json` or `judge_cases.json`. Labels A and B are in random order, so they won't know which labeller wrote which. Their decision, and any change to the guide, goes into the case file.

## Limits (state these in the thesis)

- **This isn't agreement between two people.** One labeller is an LLM, so kappa here means "a blind LLM labeller agrees with the author's labels". It doesn't show that two people agree.
- **The cases and labels were drafted with AI help,** so high agreement with another AI is expected and is weak evidence. LLMs also share blind spots. Formal Egyptian Arabic and subtle shaming are where the LLM judge is weakest, and the same could hold for an LLM labeller.
- **30 cases is a small sample.** The rare checks have only 1 or 2 positive cases each, so their kappa values are unstable.
- Only dev cases were used.
