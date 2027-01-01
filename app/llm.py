"""Minimal client for any OpenAI-compatible chat endpoint."""
import json
import random
import time

import httpx

from . import config


class LLMError(Exception):
    """The model could not be reached after retries."""


class SetupError(LLMError):
    """Retrying will not help: the key is missing or was refused."""


class BadGeneration(LLMError):
    """The provider rejected the model's own output (e.g. a malformed tool call)."""

    def __init__(self, message: str, wait_s: float = 0.0):
        super().__init__(message)
        self.wait_s = wait_s


class BadRequest(LLMError):
    """Our request was refused, e.g. too large. The model itself is fine."""


class DeadlinePassed(LLMError):
    """The caller's time budget is used up."""


class ChatClient:
    def __init__(self, transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        self.model = config.LLM_MODEL
        self._sleep = sleep
        self._resting: dict[str, float] = {}
        self._http = httpx.Client(timeout=config.LLM_TIMEOUT_S, transport=transport,
                                  headers={"Authorization": f"Bearer {config.LLM_API_KEY}"})

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             force_tool: str | None = None, deadline: float | None = None) -> tuple[dict, dict]:
        """Return (assistant message, usage). Falls back to the next model if one is unavailable."""
        if not config.LLM_API_KEY:
            raise SetupError("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
        body: dict = {"messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
        if force_tool:
            body["tool_choice"] = {"type": "function", "function": {"name": force_tool}}
        models = [self.model, *config.LLM_FALLBACK_MODELS]
        ready = [m for m in models if time.monotonic() >= self._resting.get(m, 0)] or models
        for model in ready:
            try:
                message, usage = self._chat_one({**body, "model": model}, deadline)
                return message, {**usage, "model": model}
            except (SetupError, BadGeneration, BadRequest, DeadlinePassed):
                raise   # another model would not help
            except LLMError as exc:
                error = exc
                self._resting[model] = time.monotonic() + 300   # do not make every request rediscover this
        raise error

    def _chat_one(self, body: dict, deadline: float | None) -> tuple[dict, dict]:
        """One model. Retries 429, 5xx and network errors with backoff."""
        last, waited = "", 0.0
        for attempt in range(config.LLM_MAX_RETRIES):
            delay = min(2 ** attempt, 20) + random.random()
            left = config.LLM_TIMEOUT_S if deadline is None else deadline - time.monotonic()
            if left <= 0:
                raise DeadlinePassed("request deadline passed")
            try:
                r = self._http.post(f"{config.LLM_BASE_URL}/chat/completions", json=body,
                                    timeout=min(left, config.LLM_TIMEOUT_S))
            except httpx.HTTPError as exc:
                last = type(exc).__name__
            else:
                last = f"HTTP {r.status_code}"   # never the body: it may echo the prompt
                if r.status_code == 200:
                    try:
                        return self._read(r.json(), waited)
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                        last = "unreadable response"
                elif r.status_code == 400 and "failed_generation" in r.text:
                    raise BadGeneration(self._error_message(r), waited)
                elif r.status_code in (401, 403):
                    raise SetupError(f"The model provider refused the API key ({last}).")
                elif r.status_code == 404:
                    raise LLMError(last)   # no such model: try the next one
                elif r.status_code != 429 and r.status_code < 500:
                    raise BadRequest(last)
                try:
                    delay = max(delay, float(r.headers.get("retry-after", 0)))
                except ValueError:
                    pass
                if delay > config.MAX_RETRY_WAIT_S:
                    raise LLMError(f"{last}: quota used up")
            if attempt < config.LLM_MAX_RETRIES - 1:
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise LLMError(f"{last}: no time left to wait")
                self._sleep(delay)
                waited += delay
        raise LLMError(f"model unavailable after {config.LLM_MAX_RETRIES} attempts ({last})")

    @staticmethod
    def _error_message(r: httpx.Response) -> str:
        try:
            return str(r.json()["error"]["message"])[:300]
        except (ValueError, KeyError, TypeError):
            return "no details given"

    @staticmethod
    def _read(data: dict, waited: float) -> tuple[dict, dict]:
        """Turn a provider reply into a predictable shape, or raise if it is unusable."""
        message = data["choices"][0]["message"]
        content = message.get("content")
        calls = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            args = tc["function"].get("arguments")
            calls.append({"id": tc.get("id") or f"call_{i}", "type": "function", "function": {
                # some models add a namespace, e.g. "functions.submit_answer"
                "name": (tc["function"].get("name") or "").removeprefix("functions."),
                "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
        used = data.get("usage") or {}
        return ({"content": content if isinstance(content, str) else "", "tool_calls": calls},
                {"prompt_tokens": used.get("prompt_tokens") or 0,
                 "completion_tokens": used.get("completion_tokens") or 0, "wait_s": waited})
