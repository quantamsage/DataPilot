"""AnthropicProvider response handling, using a stub client (no network, no key)."""

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from app.config import Settings
from app.services.ai_provider import (
    AIProviderError,
    AIResponseError,
    AnthropicProvider,
    build_provider,
    parse_json_object,
)

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}


class StubMessages:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client(result: Any) -> SimpleNamespace:
    return SimpleNamespace(beta=SimpleNamespace(messages=StubMessages(result)))


def _response(text: str | None, stop_reason: str = "end_turn") -> SimpleNamespace:
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(stop_reason=stop_reason, content=content)


def _provider(result: Any) -> tuple[AnthropicProvider, StubMessages]:
    client = _client(result)
    settings = Settings(_env_file=None, anthropic_api_key="test-key", anthropic_model="claude-opus-5-5", ai_effort="low")
    return AnthropicProvider(settings, client=client), client.beta.messages


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def test_returns_parsed_json_and_sends_structured_output_request() -> None:
    provider, messages = _provider(_response('{"x": 3}'))
    assert provider.complete_json("sys", "question", SCHEMA) == {"x": 3}

    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "question"}]
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert call["output_config"]["effort"] == "low"
    assert call["fallbacks"] == "default"


def test_full_request_shape_is_pinned() -> None:
    """Every argument sent to the SDK, exactly. A new, changed or missing argument fails here.

    The evaluation harness (Phase 3) measures this request; any change to it must be deliberate.
    """
    client = _client(_response('{"x": 1}'))
    settings = Settings(
        _env_file=None,
        anthropic_api_key="test-key",
        anthropic_model="claude-sonnet-5-5",
        ai_effort="medium",
        ai_max_tokens=12345,
    )
    AnthropicProvider(settings, client=client).complete_json("system text", "user text", SCHEMA)

    assert client.beta.messages.calls == [
        {
            "model": "claude-sonnet-5-5",
            "max_tokens": 12345,
            "system": "system text",
            "messages": [{"role": "user", "content": "user text"}],
            "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
    ]


def test_production_defaults_reach_the_request() -> None:
    client = _client(_response('{"x": 1}'))
    AnthropicProvider(Settings(_env_file=None, anthropic_api_key="test-key"), client=client).complete_json("s", "u", SCHEMA)
    call = client.beta.messages.calls[0]
    assert (call["model"], call["max_tokens"], call["output_config"]["effort"]) == ("claude-opus-5-5", 16000, "low")


def test_own_client_uses_production_timeout_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an injected client, the provider builds one with the configured timeout and 2 retries.

    The evaluation recorder must build its wrapped client with these same values.
    """
    seen: dict[str, Any] = {}

    def fake_anthropic(**kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs)
        return _client(_response('{"x": 1}'))

    monkeypatch.setattr(anthropic, "Anthropic", fake_anthropic)
    AnthropicProvider(Settings(_env_file=None, anthropic_api_key="test-key", ai_timeout_seconds=42.5))
    assert seen == {"api_key": "test-key", "timeout": 42.5, "max_retries": 2}


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (_response("not json"), AIResponseError),
        (_response("[1, 2]"), AIResponseError),
        (_response(None), AIResponseError),
        (_response('{"x": 1', stop_reason="max_tokens"), AIResponseError),
        (_response("", stop_reason="refusal"), AIProviderError),
    ],
)
def test_bad_responses_raise(response: Any, error: type[Exception]) -> None:
    provider, _ = _provider(response)
    with pytest.raises(error):
        provider.complete_json("sys", "q", SCHEMA)


@pytest.mark.parametrize(
    "exc",
    [
        anthropic.APIConnectionError(request=_request()),
        anthropic.APITimeoutError(request=_request()),
        anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=_request()), body=None),
        anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=_request()), body=None),
        anthropic.InternalServerError("boom", response=httpx2.Response(500, request=_request()), body=None),
    ],
)
def test_api_errors_become_provider_errors(exc: Exception) -> None:
    provider, _ = _provider(exc)
    with pytest.raises(AIProviderError):
        provider.complete_json("sys", "q", SCHEMA)


def test_parse_json_object() -> None:
    assert parse_json_object('{"a": 1}') == {"a": 1}
    for bad in ("", "nope", "1", '"str"', "null"):
        with pytest.raises(AIResponseError):
            parse_json_object(bad)


def test_build_provider_without_key_returns_none() -> None:
    assert build_provider(Settings(_env_file=None, anthropic_api_key="")) is None
    assert build_provider(Settings(_env_file=None, anthropic_api_key="   ")) is None
    assert isinstance(build_provider(Settings(_env_file=None, anthropic_api_key="k")), AnthropicProvider)


def test_api_key_not_in_settings_repr() -> None:
    settings = Settings(_env_file=None, anthropic_api_key="sk-ant-secret-value")
    assert "sk-ant-secret-value" not in repr(settings)
