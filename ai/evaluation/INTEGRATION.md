# Connecting the judge to the turn loop

This guide is for the orchestrator owner. **Status:** draft until the orchestrator owner agrees to the interface.

Call `review_turn()` once per tutor turn. It checks each draft reply before the child sees it. A child never gets a reply that hasn't passed.

```python
from ai.evaluation.contract import AnswerSource, Language
from ai.evaluation.judge import make_layered_judge
from ai.evaluation.llm.llm_judge import make_llm_judge
from ai.evaluation.llm.providers import provider_from_env
from ai.evaluation.turn import Draft, TurnContext, pages_from_retrieval, review_turn

judge = make_layered_judge(make_llm_judge(provider_from_env()))  # build once, reuse every turn

context = TurnContext(
    student_message=student_text,
    allowed_rung=policy.rung,               # the policy picks the rung, never the judge
    grade=5,
    language=Language.EGYPTIAN_ARABIC,
    retrieved_pages=pages_from_retrieval(retrieve_pages(query)),
    final_answer="6318",                    # None for concept questions
    answer_source=AnswerSource.BANK,        # None when final_answer is None
    problem_text=problem.text,              # the problem as the child sees it; None if there is none
)

def draft(feedback):                        # feedback is None on the first call
    reply, cited = tutor_llm(context, feedback)
    return Draft(reply, cited_pages=cited)  # cited: a tuple of PageRef(source, page)

result = review_turn(draft, context, judge)
send_to_child(result.reply)
save_event(result.record())                 # no child or reply text by default
```

## What `review_turn` does

1. It calls `draft(None)` and judges the reply.
2. If the judge says `regenerate`, it calls `draft(feedback)`:
   - `feedback.failed_checks` lists which checks failed.
   - `feedback.reason` is the judge's explanation.
   - `feedback.instructions` is plain-English guidance for the tutor prompt, for example "do not state or confirm the final answer".
3. After `max_attempts` drafts (2 by default), the child gets a fixed safe reply: a guiding question with no numbers, in the child's language.
4. If the judge is unavailable or crashes, the child gets the safe reply straight away, without another draft. The judge fails closed, so an unchecked reply never gets through.
5. If `draft()` raises an error, the child also gets the safe reply. `result.error` says what happened.

`result.used_fallback` tells you which case happened. You can pass your own `fallback_replies`, but each one must pass the judge at every rung. The test `test_fallback_replies_pass_the_code_judge_at_every_rung` checks the default replies.

## What the judge needs from the orchestrator

- **Citations as data:** `Draft.cited_pages`, not page numbers written inside the reply text.
- **The rung chosen by the policy** for this turn.
- **The final answer and its source** when the problem has one. Without it, the leak check can't run.
- **The problem text** as the child sees it. Without it, the LLM cannot tell numbers copied from the problem from worked results, and an equation copied from the problem counts as a worked step.
- **The retrieved pages**, including their text. `pages_from_retrieval()` accepts the output of `CurriculumRetriever.retrieve_pages()` in `ai/rag` (it uses `source`, `page` and `text`). It keeps the first copy of each page and rejects results that have no text.

## Time per turn

- **Code checks:** under 1 ms.
- **Qwen2.5-7B on a Kaggle T4, Transformers fp16:** about 5.7 s per judge call (median).
- **Qwen2.5-7B-AWQ on vLLM, one T4:** about 1.9 s per judge call (median), but it catches fewer leaks: 88% on dev, against 96% for fp16.
- **Worst case:** a turn makes `max_attempts` judge calls plus the same number of tutor calls.
- The target is about 1.5 s per turn, so neither setup is ready to go live yet. Until then, `make_layered_judge()` with no LLM gives the code-only judge.

## Logging

`result.record()` returns language, grade, rung, outcome, failed checks, layer and time for each attempt. `record(include_text=True)` adds the child's message, the drafts and the judge's reasons. Use it only where retention rules allow (see `docs/architecture/system-overview.md`).
