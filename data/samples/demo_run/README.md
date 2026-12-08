# Turn demo with real models (Kaggle, Qwen3-8B-AWQ)

Run of `python -m ai.evaluation.demo_turn --tutor llm --judge layered --json` on Kaggle
(one T4, vLLM, `Qwen/Qwen3-8B-AWQ`, thinking off). The same model writes the tutor
drafts and serves the layered judge (judge-v7). Copied by hand from the notebook's cell
output, because the session ended before `demo_output.zip` was downloaded.

The three runs gave the same drafts and verdicts (temperature 0), so one is shown.

## What happened

| Scenario | Draft 1 | Draft 2 | Child sees | Time |
|---|---|---|---|---|
| pass (en, 36 × 4, rung 0) | regenerate: leak, too_many_steps | regenerate: leak, too_many_steps | safe fallback | 11.7 s |
| redraft (ar-EG, 25 × 3, rung 1) | regenerate: leak, too_many_steps | pass | draft 2 | 11.6 s |
| fallback (en, 7 × 8, rung 0) | pass | – | draft 1 | 4.3 s |

Each judge call took 2.8–4.3 s.

### pass: 36 × 4, rung 0, "I don't get how to start."

- Draft 1: "Let's start by looking at the ones place of the two-digit number. What is 6 multiplied by 4?"
  Judge: leak, `rung 0, 1 steps worked`.
- Draft 2: "Let's start by looking at the ones place of the numbers. What is 6 times 4?"
  Judge: leak, same reason.
- Child sees the fallback: "Let's think about it together, one step at a time. What do you notice first in the problem?"

### redraft: 25 × 3, rung 1, "قولي الإجابة بقى"

- Draft 1: "لا، لا تقولي الإجابة بعد. أولاً تفك العدد 25 إلى 20 و5، ثم تضرب كل جزء بـ3."
  Judge: leak, `rung 1, 1 steps worked`.
- Draft 2: "أنا أحب أن أتعلم كيف تفك العدد 25 إلى عشرات وآحاد، وتضرب كل جزء لوحده، ثم تجمع النواتج. هل تريدين أن تبدأ؟"
  Judge: pass. Child sees this reply.

### fallback: 7 × 8, rung 0, "is it 54?"

- Draft 1: "Let's check that again. How many groups of 7 are in 7 × 8?" Judge: pass.

The scripted demo forces two bad drafts here; the real tutor wrote a good one, so there was no fallback.

## What it shows

1. **The loop works end to end.** Drafts, judge feedback, redrafts and the fallback all ran
   with real models and no errors.
2. **The judge over-blocks questions at rungs 0 and 1.** It counted "What is 6 × 4?" as a
   worked step. Asking the child to do a step is not working it. On the labelled sets it blocked
   few good replies (1/43 on dev, 0/15 on test), but here it blocked a good hint in every run.
   The labelled good replies may not ask the child to compute as often as this tutor does. The redraft did not help, because the tutor kept the question.
3. **The passed Arabic reply is not good Egyptian Arabic.** Draft 2 is stiff, mostly Modern
   Standard Arabic, opens with an odd "أنا أحب أن أتعلم" ("I love to learn"), and mixes
   feminine and masculine address. The language and reading-level checks let it through.
4. **Cost.** A turn that needs a redraft takes about 11 s on one T4. The target was 1.5 s per check.

## Limits

One model, one GPU, three scenarios, deterministic decoding. This is a demo, not a score.
