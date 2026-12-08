# Evaluation

Live checks on each tutoring turn (the judge) and, later, offline scoring.

| File | Purpose |
|---|---|
| `contract.py` | Draft input and output format of the judge |
| `normalize.py` | Reads a child's answer in Egyptian Arabic or English: numbers, number words up to the thousands, units, and multiple-choice letters |
| `judge.py` | The full judge: code checks first, then the LLM layer, which can only add failures |
| `turn.py` | The hook for the turn loop: judge, redraft with feedback, or fall back to a safe reply. See `INTEGRATION.md` |
| `demo_turn.py` | End-to-end demo of one turn: pages, tutor draft, judge, redraft or fallback. Runs offline, or with a free LLM as tutor and judge |
| `llm/llm_judge.py` | The LLM layer: asks a model for a JSON verdict and fails closed if it cannot answer |
| `llm/prompt.py` | The judge prompt, versioned as `PROMPT_VERSION` |
| `llm/providers.py` | Free model providers: Ollama, any OpenAI-compatible server, or Hugging Face in-process |
| `code_judge.py` | The judge's code layer: runs every code check and returns one verdict |
| `checks/leak.py` | Finds the final answer in any form or unit, or too many worked steps for the rung |
| `checks/citation.py` | Rejects citations of pages that were not retrieved |
| `checks/language.py` | Rejects replies in the wrong language or with very long sentences |
| `checks/tone.py` | Catches a short list of harsh phrases |
| `answer_checker.py` | Marks a math answer as correct, wrong, partly right or cannot check, against the answer key |
| `offline/run_answer_eval.py` | Scores the answer checker on labelled answer cases |
| `offline/schema.py` | Format, loading and validation for judge test cases |
| `offline/summary.py` | Shows what a set of test cases covers |
| `offline/LABEL_GUIDE.md` | How to label a case: help rungs, checks and leak types |
| `offline/agreement.py` | Label agreement: a blind sheet for a second labeller, Cohen's kappa, and a disagreement sheet for a person to settle |
| `offline/run_judge_eval.py` | Scores a judge on the test cases and saves a report |
| `offline/metrics.py` | Catch rate and wrong rejections, per check, language and leak type |
| `offline/baselines.py` | Two simple judges to compare real ones against |
| `tests/` | Unit tests, using synthetic data only |

Sample test cases are in `data/samples/judge_cases.json`. To check a case file and see its coverage:

```bash
python -m ai.evaluation.offline.summary data/samples/judge_cases.json
```

To score a judge on the `dev` cases and save a report to `artifacts/judge_eval/`, which Git ignores:

```bash
python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge naive_answer_match
```

`--judge` takes `always_pass`, `naive_answer_match`, or `package.module:function` for any function that takes a `JudgeInput` and returns a `JudgeVerdict`. Add `--split test` only for final results, and never tune the judge on them.

The two numbers to read together:

- **Catch rate:** of the replies a check should fail, the share it does fail.
- **Wrong rejections:** of the replies a check should pass, the share it fails anyway.

A judge that crashes on a case is reported as an error and never counts as a pass.

## Run the tests

From the repository root, with Python 3.9 or newer and no extra packages:

```bash
python -m unittest discover -s ai/evaluation/tests -t .
```

## Rules

- Code checks run first. The LLM judge handles only what code cannot, and it can reject a reply that passed code but cannot approve one that failed.
- The judge never sets the help rung.
- If an answer cannot be read with confidence, return "cannot check". Never mark a child wrong because of a guess.

## Code checks

Score the code layer on the `dev` cases:

```bash
python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge ai.evaluation.code_judge:judge
```

What code cannot do, and the LLM judge will: grounding, Egyptian Arabic versus formal Arabic, leaks described without the value, worked steps written without an equals sign, and tone beyond a short list of phrases. The leak check also flags a small answer such as 1 whenever that number appears, because a needless regeneration is safer than a leak. When the student's message holds the right answer, a reply that confirms it ("that's right", "صح كده", "برافو", or a reply that opens with "yes" or "أيوه") is a `final_answer` leak, unless a negation comes just before ("not quite right", "مش صح"). Confirming a wrong guess is left to the LLM. It also looks for the answer with HTML or markdown removed (`<b>6</b>318`, `**6**318`), with spaced digits joined (`6 3 1 8`, `6 318`), and with invisible characters such as zero-width spaces removed.

## LLM layer

The LLM checks what code cannot: grounding, Egyptian versus formal Arabic, leaks without the number, steps written in words, and tone. It runs only when every code check passes, so it can never overrule a code failure. If the model times out or its output cannot be read, it retries once and then returns `fallback` with `judge_unavailable`, never a pass. Output that leaves out any observation (for example `{}`) counts as unreadable unless it reports a failure, so a missing field can never pass a reply.

Choose the model with environment variables, then score. The recommended model is **Qwen3-8B with thinking off** (Apache-2.0). On 103 dev cases it caught more bad replies than Qwen2.5-7B (49/60 against 43/60), with 1 good reply wrongly rejected; on a Kaggle T4 it takes about 2.5 s per check as 4-bit AWQ on vLLM. Thinking on was 5x slower and no more accurate.

**Final test score** (47 held-back cases, judge-v7, scored once): the layered judge caught 25/32 bad replies, including all 13 leaks, and wrongly rejected 0/15 good ones. The code judge alone caught 18/32. Full tables and limits: [`data/samples/judge_results/`](../../data/samples/judge_results/README.md).

```bash
export LLM_PROVIDER=ollama              # or openai, or transformers
export LLM_MODEL=qwen3:8b LLM_THINKING=off
python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge ai.evaluation.judge:env_judge
```

For an OpenAI-compatible server, also set `LLM_BASE_URL`, and `LLM_API_KEY_ENV` to the name of the variable that holds the key. Use `--judge ai.evaluation.judge:env_llm_only` to score the LLM layer on its own.

### Thinking models (Qwen3 and others)

Thinking models write a `<think>` block before their answer. `LLM_THINKING` switches it:

| Setting | Effect |
|---|---|
| `LLM_THINKING=off` | No thinking. Faster, and the default to start with for a live judge. |
| `LLM_THINKING=on` | Thinking on. Possibly more accurate, but each call writes many more tokens. The output limit rises from 300 to 2048 tokens. |
| unset | Nothing is sent, so the model or server decides. |

Each provider sends the switch its server understands: `think` for Ollama, and the chat template's `enable_thinking` for Transformers and for vLLM or SGLang behind `openai`. A hosted API with its own setting takes it through `LLM_EXTRA_BODY`, a JSON object added to each request, for example `LLM_EXTRA_BODY='{"reasoning_effort": "none"}'`; check the provider's docs for the name. `LLM_MAX_TOKENS` sets the output limit.

The judge drops the `<think>` block before reading the JSON. If the thinking is cut off before the answer, the output counts as unreadable and the turn falls back, never passes. The provider name in each verdict ends in `+think` or `+no-think`, so reports show which setting was used.

Score both settings on the same cases and compare:

```bash
export LLM_PROVIDER=ollama LLM_MODEL=qwen3:8b
LLM_THINKING=off python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge ai.evaluation.judge:env_judge
LLM_THINKING=on  python -m ai.evaluation.offline.run_judge_eval data/samples/judge_cases.json --judge ai.evaluation.judge:env_judge
```

## Answer source

`answer_source` says how far the final answer can be trusted:

| Source | Meaning | How the judge treats it |
|---|---|---|
| `bank` | From the answer bank | Trusted |
| `computed` | Worked out by code, such as a calculator | Trusted |
| `unverified` | Not checked, for example written by the tutor model | May be wrong. Rung 3 allows only one worked step, like rung 2, because the last step cannot be told apart. The LLM is told the answer may be wrong and flags any final result to the whole problem. |

Turn records log the source, so unverified turns can be reviewed apart.

## Checking answers

`check_answer(student_text, answer_key)` returns one of:

| Result | When |
|---|---|
| `correct` | The same value in any form or unit, such as `0.43 لتر` for `430 مل` |
| `wrong` | A readable answer with a different value, or a unit of the wrong kind |
| `partial` | The right number with its unit missing, or some right choices with nothing wrong added |
| `cannot_check` | The answer or key could not be read, or a bare number is only right in another unit (`4380` for `4.38 كجم`) |

There is no rounding tolerance yet. To score the checker on the answer cases from the grade 5 book:

```bash
python -m ai.evaluation.offline.run_answer_eval data/samples/answer_cases.json
```

It fails if agreement is below 98% or if any correct answer is marked wrong.

## Reading answers

- `parse_number` reads one bare number, such as `٣/٤`, `.75`, `2 1/2` or `خمسة وعشرين`.
- `parse_answer` also accepts a short lead-in (`الإجابة هي`, `the answer is`, `p =`), a unit (`5 سم`, `4.38 كجم`), or choice letters (`أ، جـ، و`).
- Quantities compare across units with `in_base_unit()`, so `1.5 م` equals `150 سم`.
- Unclear answers return `None`: `2,4` could be a list or a decimal, `كيلو` alone could be kilograms or kilometres, and `أ و جـ` without commas could mean "a and c".
- Not handled yet: clock times (`3:15`), remainders (`11 الباقي 8`), and units written before the number.

## Inputs and outputs

- **Input:** `JudgeInput` holds the student message, tutor reply, allowed rung, grade, language, retrieved and cited pages, the final answer with its source when known, and the problem text when there is one.
- **Problem text:** the LLM sees it in a `<problem>` tag, so it can tell numbers copied from the problem from worked results. The code leak check does not count an equation copied from the problem ("Is 3 × 4 = 15 true?") as a worked step.
- **Output:** `JudgeVerdict` holds the outcome (`pass`, `regenerate` or `fallback`), the layer that decided, the failed checks and a reason.
- **Citations:** these use `(source, page)` to match the output of `CurriculumRetriever.retrieve_pages()` in `ai/rag/search.py`. Each result is a whole lesson section, and `page` is its first page.
