import json

import httpx
import pytest

from grok_agent_arena.errors import ProviderError
from grok_agent_arena.load import ScriptedReply, load_bundled_scripts
from grok_agent_arena.providers import (
    OpenAICompatibleProvider,
    SimulatorProvider,
    estimate_tokens,
    resolve_credentials,
)


def _success_body(content: str, usage: dict | None = None) -> dict:
    body = {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    }
    if usage is not None:
        body["usage"] = usage
    return body


def test_live_client_parses_usage_and_hides_the_key_on_errors():
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        body = json.loads(request.content.decode())
        seen["model"] = body["model"]
        seen["prompt"] = body["messages"][0]["content"]
        if body["model"] == "broken":
            return httpx.Response(401, text="rejected secret-value")
        return httpx.Response(
            200,
            json=_success_body('{"ok": true}', {"prompt_tokens": 11, "completion_tokens": 4}),
        )

    with OpenAICompatibleProvider(
        base_url="https://api.x.ai/v1/",
        api_key="secret-value",
        transport=httpx.MockTransport(handler),
    ) as provider:
        completion = provider.complete(
            model="grok-4-fast",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0,
            task_id="ignored",
        )
        with pytest.raises(ProviderError) as caught:
            provider.complete(
                model="broken",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0,
            )

    assert seen["url"] == "https://api.x.ai/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-value"
    assert seen["model"] == "broken"
    assert completion.text == '{"ok": true}'
    assert completion.prompt_tokens == 11
    assert completion.completion_tokens == 4
    assert completion.latency_source == "measured"
    assert completion.usage_estimated is False
    assert completion.latency_ms >= 0
    message = str(caught.value)
    assert "401" in message
    assert "secret-value" not in message
    assert "[redacted]" in message
    assert "Bearer" not in message


def test_missing_usage_is_estimated_from_characters():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_success_body("abcd"))

    with OpenAICompatibleProvider(
        base_url="https://api.x.ai/v1",
        api_key="local",
        transport=httpx.MockTransport(handler),
    ) as provider:
        completion = provider.complete(
            model="grok-4",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0,
        )
    assert completion.usage_estimated is True
    assert completion.prompt_tokens == estimate_tokens("hello")
    assert completion.completion_tokens == estimate_tokens("abcd")


def test_list_content_is_joined():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": '{"ok":'}, {"text": " true}"}]
                        }
                    }
                ]
            },
        )

    with OpenAICompatibleProvider(
        base_url="https://api.x.ai/v1",
        api_key="local",
        transport=httpx.MockTransport(handler),
    ) as provider:
        completion = provider.complete(
            model="grok-4",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0,
        )
    assert completion.text == '{"ok": true}'


def test_credentials_prefer_arena_variables_and_default_to_xai():
    key, url = resolve_credentials(
        {
            "OPENAI_API_KEY": "openai",
            "XAI_API_KEY": "xai",
            "ARENA_API_KEY": "arena",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "ARENA_BASE_URL": "https://api.x.ai/v1/",
        }
    )
    assert key == "arena"
    assert url == "https://api.x.ai/v1"
    assert resolve_credentials({}) == (None, "https://api.x.ai/v1")
    blank, fallback = resolve_credentials({"ARENA_API_KEY": "  ", "OPENAI_API_KEY": "sk"})
    assert blank == "sk"
    assert fallback == "https://api.x.ai/v1"


def test_simulator_is_deterministic_and_ignores_the_prompt():
    provider = SimulatorProvider(load_bundled_scripts())
    kwargs = {"model": "grok-4", "temperature": 0.2, "task_id": "ticket-extract"}
    first = provider.complete(messages=[{"role": "user", "content": "one"}], **kwargs)
    second = provider.complete(
        messages=[{"role": "user", "content": "completely different"}],
        model="grok-4",
        temperature=0.9,
        task_id="ticket-extract",
    )
    assert first == second
    assert first.latency_source == "scripted"
    assert first.latency_ms == 1680
    assert first.usage_estimated is False
    with pytest.raises(ProviderError):
        provider.complete(
            model="grok-4",
            messages=[{"role": "user", "content": "x"}],
            temperature=0,
            task_id="missing-task",
        )


def test_script_presentations():
    fenced = ScriptedReply(1, 1, 1, '{"ok": true}', presentation="fence").render()
    wrapped = ScriptedReply(
        1, 1, 1, '{"ok": true}', presentation="preamble", preamble="Triage result:"
    ).render()
    assert fenced.startswith("```json")
    assert wrapped.startswith("Triage result:")
