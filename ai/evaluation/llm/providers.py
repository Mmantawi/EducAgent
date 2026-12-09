"""Model providers for the LLM judge, behind one small interface so models can be swapped.

Every provider takes a system prompt and a user prompt and returns the model's text.
Any failure raises ProviderError, which the judge turns into a safe fallback.

- OllamaProvider: a model served by Ollama, usually on this machine.
- OpenAICompatibleProvider: any server with an OpenAI-style /chat/completions route,
  such as vLLM or llama.cpp. API keys are read from an environment variable, never code.
- TransformersProvider: runs a Hugging Face model in this process, for Kaggle.
  Needs torch and transformers, which are not project dependencies.

provider_from_env() builds one from LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL and
LLM_API_KEY_ENV, so the scoring command can switch models without code changes.

Thinking models such as Qwen3 write a <think> block before answering. LLM_THINKING turns
it on or off: "off" is faster and the right default for a live judge; "on" may be more
accurate, so score both on the dev cases. Unset, nothing is sent and the model or server
decides. Each provider sends the switch its server understands: "think" for Ollama, and
the chat template's enable_thinking for Transformers and for vLLM or SGLang. Hosted APIs
that use another setting take it through LLM_EXTRA_BODY instead, for example
LLM_EXTRA_BODY='{"reasoning_effort": "none"}' (check the provider's docs).
With thinking on, the output limit rises from 300 to 2048 tokens so the thinking does not
cut off the JSON; LLM_MAX_TOKENS overrides it.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional

DEFAULT_MAX_TOKENS = 300
THINKING_MAX_TOKENS = 2048

try:
    from typing import Protocol
except ImportError:  # Python 3.7
    Protocol = object


class ProviderError(RuntimeError):
    """The model could not be reached or did not answer."""


class Provider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


def _post_json(url: str, payload: dict, timeout: float, headers: Optional[dict] = None) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        raise ProviderError(f"{url}: {type(error).__name__}: {error}") from error


def _thinking_suffix(thinking: Optional[bool]) -> str:
    return "" if thinking is None else ("+think" if thinking else "+no-think")


def _max_tokens(max_tokens: Optional[int], thinking: Optional[bool]) -> int:
    if max_tokens is not None:
        return max_tokens
    return THINKING_MAX_TOKENS if thinking else DEFAULT_MAX_TOKENS


class OllamaProvider:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: float = 60,
                 thinking: Optional[bool] = None, max_tokens: Optional[int] = None):
        self.name = f"ollama:{model}{_thinking_suffix(thinking)}"
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.thinking, self.max_tokens = thinking, max_tokens

    def complete(self, system: str, user: str) -> str:
        options = {"temperature": 0}
        if self.max_tokens is not None or self.thinking:
            options["num_predict"] = _max_tokens(self.max_tokens, self.thinking)
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": "json",
            "options": options,
        }
        if self.thinking is not None:
            payload["think"] = self.thinking  # Ollama returns the thinking apart from the content
        reply = _post_json(f"{self.base_url}/api/chat", payload, self.timeout)
        try:
            return reply["message"]["content"]
        except (KeyError, TypeError) as error:
            raise ProviderError(f"Unexpected Ollama response: {str(reply)[:200]}") from error


class OpenAICompatibleProvider:
    def __init__(self, model: str, base_url: str, api_key: Optional[str] = None, timeout: float = 60,
                 json_mode: bool = True, max_tokens: Optional[int] = None, thinking: Optional[bool] = None,
                 extra_body: Optional[dict] = None):
        self.name = f"openai-compatible:{model}{_thinking_suffix(thinking)}"
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.api_key, self.json_mode, self.thinking = api_key, json_mode, thinking
        self.max_tokens = _max_tokens(max_tokens, thinking)
        self.extra_body = dict(extra_body or {})

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.thinking}  # vLLM and SGLang
        payload.update(self.extra_body)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        reply = _post_json(f"{self.base_url}/chat/completions", payload, self.timeout, headers)
        try:
            return reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(f"Unexpected response: {str(reply)[:200]}") from error


class TransformersProvider:
    """Runs a chat model in this process. Loads it on first use."""

    def __init__(self, model: str, max_new_tokens: Optional[int] = None, thinking: Optional[bool] = None):
        self.name = f"transformers:{model}{_thinking_suffix(thinking)}"
        self.model_id, self.thinking = model, thinking
        self.max_new_tokens = _max_tokens(max_new_tokens, thinking)
        self._model = self._tokenizer = None

    def _load(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ProviderError("TransformersProvider needs torch and transformers installed.") from error
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.float16, device_map="auto")
        self._model.eval()

    def complete(self, system: str, user: str) -> str:
        if self._model is None:
            self._load()
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Chat templates without enable_thinking ignore it.
        template_options = {} if self.thinking is None else {"enable_thinking": self.thinking}
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     **template_options)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        try:
            with torch.inference_mode():
                output = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        except RuntimeError as error:
            raise ProviderError(f"Generation failed: {error}") from error
        return self._tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def provider_from_env(environ=None) -> Provider:
    environ = os.environ if environ is None else environ
    kind = environ.get("LLM_PROVIDER", "").strip().lower()
    model = environ.get("LLM_MODEL", "").strip()
    timeout = float(environ.get("LLM_TIMEOUT", "60"))
    if not kind or not model:
        raise ProviderError("Set LLM_PROVIDER (ollama, openai, transformers) and LLM_MODEL.")
    thinking = _thinking_from_env(environ.get("LLM_THINKING", ""))
    max_tokens = _int_from_env(environ.get("LLM_MAX_TOKENS", ""), "LLM_MAX_TOKENS")
    if kind == "ollama":
        return OllamaProvider(model, environ.get("LLM_BASE_URL", "http://localhost:11434"), timeout, thinking, max_tokens)
    if kind == "openai":
        base_url = environ.get("LLM_BASE_URL", "").strip()
        if not base_url:
            raise ProviderError("Set LLM_BASE_URL for an OpenAI-compatible server.")
        key_name = environ.get("LLM_API_KEY_ENV", "").strip()
        return OpenAICompatibleProvider(
            model, base_url, environ.get(key_name) if key_name else None, timeout,
            max_tokens=max_tokens, thinking=thinking, extra_body=_json_from_env(environ.get("LLM_EXTRA_BODY", "")),
        )
    if kind == "transformers":
        return TransformersProvider(model, max_tokens, thinking)
    raise ProviderError(f"Unknown LLM_PROVIDER {kind!r}.")


_ON = {"on", "true", "yes", "1"}
_OFF = {"off", "false", "no", "0"}


def _thinking_from_env(value: str) -> Optional[bool]:
    value = value.strip().lower()
    if not value:
        return None
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise ProviderError(f"LLM_THINKING must be on or off, got {value!r}.")


def _int_from_env(value: str, name: str) -> Optional[int]:
    if not value.strip():
        return None
    try:
        number = int(value)
    except ValueError:
        raise ProviderError(f"{name} must be a whole number, got {value!r}.") from None
    if number < 1:
        raise ProviderError(f"{name} must be at least 1, got {number}.")
    return number


def _json_from_env(value: str) -> Optional[dict]:
    if not value.strip():
        return None
    try:
        data = json.loads(value)
    except ValueError:
        raise ProviderError("LLM_EXTRA_BODY must be a JSON object.") from None
    if not isinstance(data, dict):
        raise ProviderError("LLM_EXTRA_BODY must be a JSON object.")
    return data
