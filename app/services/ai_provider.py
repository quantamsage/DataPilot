"""AI provider abstraction.

The rest of the application only depends on :class:`AIProvider`: send a system
prompt and a user message, get back a JSON object matching a given JSON Schema.
Swapping in another LLM vendor means writing one more implementation of
``complete_json``; nothing else changes.

The AI never touches the database. It only receives text the backend chooses to
send (schema summary, question, query results) and returns JSON that the
backend validates before using.
"""

import json
from typing import Any, Protocol

import anthropic

from app.config import Settings


class AIProviderError(Exception):
    """The AI service could not be reached or refused/failed to answer (not retryable here)."""


class AIResponseError(Exception):
    """The AI answered, but the answer is not valid JSON matching the expected shape."""


class AIProvider(Protocol):
    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON object conforming to ``schema``.

        Raises AIProviderError for transport/service failures and AIResponseError
        when the reply cannot be parsed as a JSON object.
        """
        ...


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise AIResponseError("The AI response was not valid JSON.") from exc
    if not isinstance(value, dict):
        raise AIResponseError("The AI response was not a JSON object.")
    return value


class AnthropicProvider:
    """Claude via the official Anthropic SDK, using structured outputs for JSON replies."""

    # Server-side fallback: if a safety classifier declines, the API re-runs the
    # request on Anthropic's recommended fallback model instead of failing.
    # Opt-in per request; left out entirely when ``ai_server_fallback`` is off.
    _FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._model = settings.anthropic_model
        self._max_tokens = settings.ai_max_tokens
        self._effort = settings.ai_effort
        self._server_fallback = settings.ai_server_fallback
        self._client = client or anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.ai_timeout_seconds,
            max_retries=2,
        )

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user_message}],
            "output_config": {
                "effort": self._effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        }
        if self._server_fallback:
            request["betas"] = [self._FALLBACK_BETA]
            request["fallbacks"] = "default"
        try:
            response = self._client.beta.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise AIProviderError("The AI service rejected the API key.") from exc
        except anthropic.RateLimitError as exc:
            raise AIProviderError("The AI service is rate-limiting requests. Try again shortly.") from exc
        except anthropic.APITimeoutError as exc:
            raise AIProviderError("The AI service did not respond in time.") from exc
        except anthropic.APIStatusError as exc:
            raise AIProviderError(f"The AI service returned an error (HTTP {exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise AIProviderError("Could not connect to the AI service.") from exc

        if response.stop_reason == "refusal":
            raise AIProviderError("The AI declined to answer this request.")
        if response.stop_reason == "max_tokens":
            raise AIResponseError("The AI response was cut off before it was complete.")

        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            raise AIResponseError("The AI response contained no text.")
        return parse_json_object(text)


def build_provider(settings: Settings) -> AIProvider | None:
    """Return the configured provider, or None when no API key is set."""
    if not settings.ai_configured:
        return None
    return AnthropicProvider(settings)
