"""Calls any OpenAI-compatible chat endpoint (vLLM, llama.cpp, Ollama, OpenRouter) for one lesson."""

import json
import re
from typing import Protocol

from pydantic import ValidationError

from eduagent_kg.extraction.provider import ModelOutputError, OutputCutOffError, TransientProviderError

from .prompt import MAX_QUESTIONS, SHORTER_LIMIT, SHORTER_PROMPT, skill_label
from .schemas import AnswerType, QuestionDraft, QuestionKind

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# Models copy LaTeX such as \times or \boxed without escaping the backslash, so JSON reads
# "\t" as a tab and "\b" as a backspace. Put the backslash back. \n stays a newline: a
# newline followed by a word is common in real text.
LATEX_ESCAPES = re.compile(r"[\x08\x0c]|[\t\r](?=[A-Za-z]{2})")
LATEX_RESTORE = {"\x08": "\\b", "\x0c": "\\f", "\t": "\\t", "\r": "\\r"}
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


class QuestionModel(Protocol):
    model_name: str

    def ask(self, prompt: str, skill_count: int) -> tuple[str, list[str]]:
        """The model's raw JSON answer, and warnings about how it was obtained."""


def response_schema(skill_count: int, max_questions: int = MAX_QUESTIONS) -> dict:
    """Every field is required: with constrained decoding an optional field may be skipped."""
    skill_ids = {"type": "array", "items": {"type": "string", "enum": [skill_label(i) for i in range(skill_count)]},
                 "maxItems": 3}
    if not skill_count:
        skill_ids = {"type": "array", "items": {"type": "string"}, "maxItems": 0}
    question = {
        "type": "object",
        "properties": {
            "source_text": {"type": "string"},
            "question": {"type": "string"},
            "answer_type": {"type": "string", "enum": [t.value for t in AnswerType]},
            "choices": {"type": "array", "items": {"type": "string"}},
            "answer": {"type": "string"},
            "answer_in_text": {"type": "boolean"},
            "expression": {"type": "string"},
            "kind": {"type": "string", "enum": [k.value for k in QuestionKind]},
            "needs_figure": {"type": "boolean"},
            "skill_ids": skill_ids,
        },
        "additionalProperties": False,
    }
    question["required"] = list(question["properties"])
    return {
        "type": "object",
        "properties": {"questions": {"type": "array", "items": question, "maxItems": max_questions}},
        "required": ["questions"],
        "additionalProperties": False,
    }


def parse_questions(raw_text: str, warnings: list[str]) -> list[QuestionDraft]:
    """Keep every valid question; describe each dropped one in ``warnings``."""
    text = FENCE_RE.sub("", THINK_RE.sub("", raw_text).strip()).strip()
    if not text:
        raise ModelOutputError("Model returned an empty response", raw_text=raw_text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"Model output is not valid JSON: {exc}", raw_text=raw_text) from exc
    if isinstance(payload, list):
        payload = {"questions": payload}
    if not isinstance(payload, dict) or not isinstance(payload.get("questions", []), list):
        raise ModelOutputError("Model output has no `questions` list", raw_text=raw_text)
    drafts = []
    for number, item in enumerate(payload.get("questions") or [], start=1):
        if isinstance(item, dict):
            item = {key: _restore_latex(value) for key, value in item.items()}
        try:
            drafts.append(QuestionDraft.model_validate(item))
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join(str(part) for part in error.get("loc", ())) or "item"
            warnings.append(f"Dropped question {number}: {where}: {error.get('msg')}")
    return drafts


def _restore_latex(value):
    if isinstance(value, str):
        return LATEX_ESCAPES.sub(lambda m: LATEX_RESTORE[m.group(0)], value)
    if isinstance(value, list):
        return [_restore_latex(item) for item in value]
    return value


class OpenAICompatibleQuestionModel:
    def __init__(self, *, base_url: str, model: str, api_key: str | None = None, max_tokens: int = 8000,
                 timeout: float = 300.0, structured_output: bool = True, disable_thinking: bool = True) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("The `openai` package is required") from exc
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=0)
        self.model_name = model
        self.max_tokens = max_tokens
        self.structured_output = structured_output
        self.disable_thinking = disable_thinking

    def ask(self, prompt: str, skill_count: int) -> tuple[str, list[str]]:
        messages = [
            {"role": "system", "content": "You return only JSON that matches the requested schema."},
            {"role": "user", "content": prompt},
        ]
        try:
            return self._chat(messages, response_schema(skill_count)), []
        except OutputCutOffError:
            # Requests run at temperature 0, so asking the same again would be cut off again.
            messages[-1]["content"] += "\n\n" + SHORTER_PROMPT
            raw = self._chat(messages, response_schema(skill_count, SHORTER_LIMIT))
            return raw, [f"The first answer was cut off; at most {SHORTER_LIMIT} questions were asked for"]

    def _chat(self, messages: list[dict], schema: dict) -> str:
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        kwargs: dict = {}
        if self.structured_output:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "QuestionBankDraft", "schema": schema}}
        if self.disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        try:
            response = self._client.chat.completions.create(
                model=self.model_name, messages=messages, max_tokens=self.max_tokens, temperature=0.0, **kwargs,
            )
        except (APIConnectionError, APITimeoutError) as exc:
            raise TransientProviderError(f"Model server unreachable: {exc}") from exc
        except APIStatusError as exc:
            if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
                raise TransientProviderError(f"Model server error {exc.status_code}") from exc
            raise ModelOutputError(f"Model request rejected ({exc.status_code}): {exc}") from exc
        choice = response.choices[0]
        raw_text = choice.message.content or ""
        if choice.finish_reason == "length":
            raise OutputCutOffError(f"Output hit max_tokens={self.max_tokens}", raw_text=raw_text)
        return raw_text
