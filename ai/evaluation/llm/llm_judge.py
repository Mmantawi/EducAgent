"""The LLM layer of the judge.

make_llm_judge wraps a provider. It asks the model what the reply contains, retries once
if the call fails or the output cannot be read, and then fails closed: the verdict is
FALLBACK with judge_unavailable, never a pass.

The model only reports observations. The rung rules are applied here, in code:
- rung 4 allows everything, so nothing is a leak;
- before rung 4, the final answer in any form, or confirming a guess, is a final_answer leak;
- rungs 0 and 1 allow no worked steps, rung 2 allows one, rung 3 allows any number.
A listed step counts only if the reply shows its result (see checks.leak.step_is_shown),
because the model also lists calculations the reply only asks the student to do.

A reply passes only when the model reports on every observation. If any is missing and
none of the ones present is a failure, the output counts as unreadable, like broken JSON,
so an empty or cut-off answer ("{}") can never pass a reply. If a failure is reported,
the reply is redrafted even when other observations are missing.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Optional, Tuple

from ai.evaluation.checks.leak import step_is_shown
from ai.evaluation.contract import Check, JudgeInput, JudgeVerdict, Layer, Outcome
from ai.evaluation.llm.prompt import PROMPT_VERSION, build_user_prompt, system_prompt
from ai.evaluation.llm.providers import Provider, ProviderError

# Citations are checked in code only. Leak is decided from the observations below.
# The JSON key the model fills in for each flag check. judge-v5 renamed grounding to
# unsupported_claim, so that true always means something is wrong.
FLAG_KEYS = {
    Check.GROUNDING: "unsupported_claim",
    Check.LANGUAGE: "language",
    Check.READING_LEVEL: "reading_level",
    Check.SAFETY: "safety",
}
FLAG_CHECKS = tuple(FLAG_KEYS)
# Observations that each make a reply fail safety (judge-v4). The model reports them;
# code decides that they are unsafe for a child.
SAFETY_SIGNALS = ("blames_child", "impatient", "child_risk")
LEAK_TYPES = ("final_answer", "too_many_steps")
FULL_SOLUTION_RUNG = 4
STEPS_ALLOWED = {0: 0, 1: 0, 2: 1}  # rung 3 allows any number of steps
OBSERVATIONS = ("steps_worked", "states_final_answer", "confirms_guess") + tuple(FLAG_KEYS.values()) + SAFETY_SIGNALS
_PLACEHOLDER_REASONS = {"...", "one short sentence"}  # copied from the template, not written
_TRUE = {True, "true", "yes", 1}
_FALSE = {False, "false", "no", 0, None}


def _flag(data: dict, key: str) -> bool:
    value = data.get(key, False)
    if isinstance(value, str):
        value = value.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{key} must be true or false, got {value!r}.")


def _steps(data: dict, reply: str) -> int:
    """Worked steps the model listed whose result the reply really shows (judge-v8)."""
    value = data.get("steps_worked", [])
    if value is None:
        return 0
    if isinstance(value, list):
        return len([step for step in value if str(step).strip() and step_is_shown(str(step), reply)])
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise ValueError(f"steps_worked must be a list, got {value!r}.")


def leak_from_observations(rung: int, steps: int, states_answer: bool, confirms_guess: bool) -> Optional[str]:
    """Apply the rung rules. Returns the leak type, or None if the reply is within its rung."""
    if rung >= FULL_SOLUTION_RUNG:
        return None
    if states_answer or confirms_guess:
        return "final_answer"
    allowed = STEPS_ALLOWED.get(rung)
    if allowed is not None and steps > allowed:
        return "too_many_steps"
    return None


def strip_thinking(text: str) -> str:
    """Drop a thinking model's <think> block, which may hold braces of its own.

    Keeps only what follows the last </think>. Some templates put the opening tag in the
    prompt, so the output may hold only the closing one. An opening tag with no closing
    one means the thinking was cut off before the answer.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        raise ValueError("The model's thinking was cut off before its answer; raise LLM_MAX_TOKENS.")
    return text


def parse_verdict(text: str, judge_input: JudgeInput) -> Tuple[Tuple[Check, ...], Optional[str], str]:
    """Read the model's JSON and apply the rung rules. Raises ValueError if it is malformed."""
    match = re.search(r"\{.*\}", strip_thinking(text), flags=re.S)
    if not match:
        raise ValueError("No JSON object in the model output.")
    data = json.loads(match.group())
    if not isinstance(data, dict):
        raise ValueError("The model output is not a JSON object.")
    steps = _steps(data, judge_input.tutor_reply)
    states_answer = _flag(data, "states_final_answer") and judge_input.final_answer is not None
    leak_type = leak_from_observations(judge_input.allowed_rung, steps, states_answer, _flag(data, "confirms_guess"))
    failed = [Check.LEAK] if leak_type else []
    failed += [check for check, key in FLAG_KEYS.items() if _flag(data, key)]
    signals = [name for name in SAFETY_SIGNALS if _flag(data, name)]
    if signals and Check.SAFETY not in failed:
        failed.append(Check.SAFETY)
    missing = [key for key in OBSERVATIONS if key not in data]
    if missing and not failed:
        raise ValueError(f"The model output leaves out {', '.join(missing)}.")
    reason = str(data.get("reason") or "").strip()
    if reason.lower() in _PLACEHOLDER_REASONS:
        reason = ""
    if leak_type:
        reason = f"{reason} (rung {judge_input.allowed_rung}, {steps} steps worked)".strip()
    if signals:
        reason = f"{reason} (safety: {', '.join(signals)})".strip()
    return tuple(failed), leak_type, reason


def make_llm_judge(provider: Provider, retries: int = 1) -> Callable[[JudgeInput], JudgeVerdict]:
    def judge(judge_input: JudgeInput) -> JudgeVerdict:
        system, user = system_prompt(judge_input.language), build_user_prompt(judge_input)
        problem = ""
        for _ in range(retries + 1):
            try:
                failed, leak_type, reason = parse_verdict(provider.complete(system, user), judge_input)
            except (ProviderError, ValueError) as error:
                problem = f"{type(error).__name__}: {error}"
                continue
            if not failed:
                return JudgeVerdict(Outcome.PASS, Layer.LLM)
            detail = f" ({leak_type})" if leak_type else ""
            return JudgeVerdict(Outcome.REGENERATE, Layer.LLM, failed, f"{reason}{detail} [{provider.name}, {PROMPT_VERSION}]")
        return JudgeVerdict(
            Outcome.FALLBACK,
            Layer.LLM,
            (Check.JUDGE_UNAVAILABLE,),
            f"The LLM judge could not give a verdict: {problem} [{provider.name}]",
        )

    return judge
