"""Chat providers: a deterministic simulator and an OpenAI-compatible client.

The live client talks to any server that implements
``POST {base_url}/chat/completions``, including xAI at
``https://api.x.ai/v1``. The API key is read from the environment by the
CLI and is never stored in the repository.
"""

from __future__ import annotations

import json
import time
from typing import Protocol

import httpx

from grok_agent_arena import __version__
from grok_agent_arena.errors import ConfigError, ProviderError
from grok_agent_arena.load import ScriptLibrary
from grok_agent_arena.models import Completion


class ChatProvider(Protocol):
    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        task_id: str | None = None,
    ) -> Completion:
        """Return one chat completion for ``model``."""


def estimate_tokens(text: str) -> int:
    """Rough stand-in used only when an API response omits usage.

    One token per four characters, rounded up. Empty text is zero tokens.
    This is not a tokenizer and is labeled ``usage_estimated`` on the trial.
    """

    if not text:
        return 0
    return (len(text) + 3) // 4


def resolve_credentials(
    env: dict[str, str],
    *,
    base_url: str | None = None,
) -> tuple[str | None, str]:
    """Resolve an API key and base URL from flags and the environment.

    Key order is ``ARENA_API_KEY``, then ``XAI_API_KEY``, then
    ``OPENAI_API_KEY``. URL order is the explicit flag, then
    ``ARENA_BASE_URL``, then ``OPENAI_BASE_URL``, then the xAI API.
    Blank values are treated as unset. The key may be ``None`` so the
    caller can print a message that points at offline mode.
    """

    api_key = None
    for name in ("ARENA_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY"):
        value = env.get(name, "").strip()
        if value:
            api_key = value
            break
    resolved_url = base_url or env.get("ARENA_BASE_URL") or env.get("OPENAI_BASE_URL")
    resolved_url = (resolved_url or "https://api.x.ai/v1").strip()
    if not resolved_url:
        raise ConfigError("base URL is empty")
    return api_key, resolved_url.rstrip("/")


class SimulatorProvider:
    """Replay scripted replies keyed by model id and task id.

    Message text and temperature are ignored on purpose. Editing a prompt
    without editing the script still replays the old completion, which keeps
    a demo repeatable and makes the fixture the thing you read.
    """

    def __init__(self, scripts: ScriptLibrary) -> None:
        self._scripts = scripts

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        task_id: str | None = None,
    ) -> Completion:
        del messages, temperature
        if not task_id:
            raise ProviderError("the simulator needs a task id")
        try:
            script = self._scripts.reply_for(model, task_id)
        except ConfigError as exc:
            raise ProviderError(str(exc)) from exc
        return Completion(
            model=model,
            text=script.render(),
            prompt_tokens=script.prompt_tokens,
            completion_tokens=script.completion_tokens,
            latency_ms=script.latency_ms,
            latency_source="scripted",
            usage_estimated=False,
            finish_reason="stop",
        )


class OpenAICompatibleProvider:
    """Minimal client for ``/chat/completions`` style servers."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ConfigError("API key is empty")
        if not base_url.strip():
            raise ConfigError("base URL is empty")
        if timeout <= 0:
            raise ConfigError("timeout must be positive")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatibleProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        task_id: str | None = None,
    ) -> Completion:
        del task_id
        url = f"{self._base_url}/chat/completions"
        payload = {"model": model, "messages": messages, "temperature": temperature}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"grok-agent-arena/{__version__}",
        }
        started = time.perf_counter()
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"chat completion timed out for model {model}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"chat completion request failed for model {model}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            detail = response.text[:300].replace(self._api_key, "[redacted]")
            raise ProviderError(
                f"HTTP {response.status_code} from chat completions for model {model}: {detail}"
            )
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError(f"chat completion for model {model} returned non-JSON") from exc
        text, finish_reason = _message_text(data, model)
        prompt_tokens, completion_tokens, estimated = _usage(data, messages, text)
        return Completion(
            model=model,
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            latency_source="measured",
            usage_estimated=estimated,
            finish_reason=finish_reason,
        )


def _message_text(data: object, model: str) -> tuple[str, str]:
    if not isinstance(data, dict):
        raise ProviderError(f"chat completion for model {model} was not an object")
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(
            f"chat completion for model {model} is missing choices[0].message"
        ) from exc
    finish = str(choice.get("finish_reason") or "stop")
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        return "", finish
    if isinstance(content, str):
        return content, finish
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                raise ProviderError(
                    f"chat completion for model {model} has an unsupported content part"
                )
        return "".join(parts), finish
    raise ProviderError(f"chat completion for model {model} content is not text")


def _usage(
    data: dict[str, object],
    messages: list[dict[str, str]],
    text: str,
) -> tuple[int, int, bool]:
    usage = data.get("usage")
    if isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage:
        prompt_tokens = _token_count(usage["prompt_tokens"], "prompt_tokens")
        completion_tokens = _token_count(usage["completion_tokens"], "completion_tokens")
        return prompt_tokens, completion_tokens, False
    prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
    return estimate_tokens(prompt_text), estimate_tokens(text), True


def _token_count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProviderError(f"usage.{label} must be a non-negative integer")
    return value
