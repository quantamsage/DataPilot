"""Loopback-only client for the local Ollama engine (L1 addendum §B.4, §C).

Evaluation tooling only: the web app never imports this module, and nothing here is
reachable from DataPilot's production request path.

Fixed by construction, with no option, environment variable or file to change them:

* the endpoint, the approved loopback address ``ENDPOINT``;
* the model name and its pinned digest;
* the inference options (L1-U4).

The HTTP client ignores proxy and other environment settings (``trust_env=False``) and
never follows redirects. Requests go to ``/api/chat`` with separate system and user
messages. The response format is chosen once per run (L1-U3) and never changes
during it: a format rejection aborts the run instead of falling back.

Errors map onto DataPilot's provider contract: transport problems, timeouts and HTTP
errors raise ``AIProviderError``; an unusable answer raises ``AIResponseError``.
Conditions that make the whole run untrustworthy (another model answering, a redirect,
a format rejection, the run deadline) raise ``LocalAbort``. That is a
``BaseException``, so it passes through the pipeline's and the runner's ``except
Exception`` handlers and stops the run. The runner then keeps the partial evidence.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.services.ai_provider import AIProviderError, AIResponseError, parse_json_object
from app.services.analysis_pipeline import SQL_RESPONSE_SCHEMA
from evals.recorder import CallRecord

ENDPOINT = "http://127.0.0.1:11434"
MODEL = "qwen2.5-coder:3b"
MODEL_DIGEST = "f72c60cabf6237b07f6e632b2c48d533cef25eda2efbd34bed21c5e9c01e6225"
ENGINE_VERSION = "0.40.23"
OPTIONS: dict[str, int | float] = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1024}
KEEP_ALIVE = "30m"
CALL_TIMEOUT_SECONDS = 300.0
CONNECT_TIMEOUT_SECONDS = 5.0
MIN_CALL_SECONDS = 1.0  # less run time than this left: do not start another call
FORMAT_MODES = ("schema", "json")
JSON_MODE_INSTRUCTION = "\n\nReturn only a JSON object matching this JSON schema:\n"
TELEMETRY_FIELDS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_cached_count",
                    "prompt_eval_duration", "eval_count", "eval_duration")
COST_NOTE = "Local inference; no API charge."


class LocalAbort(BaseException):
    """Stop the whole local run; the runner records the reason and keeps partial results."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DeadlineReached(LocalAbort):
    """The run-level deadline has passed (or too little of it is left for another call)."""


@dataclass
class Deadline:
    """Run-level deadline on the monotonic clock. ``None`` means no deadline (tests only)."""

    at: float | None
    clock: Callable[[], float] = time.monotonic

    @classmethod
    def after(cls, seconds: float, clock: Callable[[], float] = time.monotonic) -> "Deadline":
        return cls(clock() + seconds, clock)

    def remaining(self) -> float | None:
        return None if self.at is None else self.at - self.clock()

    def call_budget(self, cap: float = CALL_TIMEOUT_SECONDS) -> float:
        """Seconds the next call may take: the per-call timeout, cut to the run time left."""
        left = self.remaining()
        if left is None:
            return cap
        if left < MIN_CALL_SECONDS:
            raise DeadlineReached("run deadline reached")
        return min(cap, left)

    def check(self) -> None:
        left = self.remaining()
        if left is not None and left < MIN_CALL_SECONDS:
            raise DeadlineReached("run deadline reached")


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """The only way this package builds an HTTP client. Tests pass a mock transport."""
    return httpx.Client(base_url=ENDPOINT, trust_env=False, follow_redirects=False, transport=transport,
                        timeout=httpx.Timeout(CALL_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS))


@dataclass
class ChatResult:
    content: str
    served_model: str | None
    done_reason: str | None
    telemetry: dict[str, Any]
    unavailable: list[dict[str, str]]
    request_sha256: str


def request_body(system: str, user: str, schema: dict[str, Any] | None, format_mode: str) -> dict[str, Any]:
    """The exact /api/chat body. In ``json`` mode the schema travels in the user text."""
    if format_mode not in FORMAT_MODES:
        raise ValueError(f"unknown format mode {format_mode!r}")
    body: dict[str, Any] = {"model": MODEL, "stream": False, "options": dict(OPTIONS), "keep_alive": KEEP_ALIVE}
    if schema is not None and format_mode == "json":
        user = user + JSON_MODE_INSTRUCTION + json.dumps(schema, ensure_ascii=False, sort_keys=True)
    messages = [{"role": "system", "content": system}] if system else []
    body["messages"] = [*messages, {"role": "user", "content": user}]
    if schema is not None:
        body["format"] = schema if format_mode == "schema" else "json"
    return body


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class LocalEngine:
    """HTTP calls to the local engine. Metadata endpoints never run the model."""

    def __init__(self, client: httpx.Client, deadline: Deadline | None = None) -> None:
        if str(client.base_url).rstrip("/") != ENDPOINT:
            raise LocalAbort("local client is not bound to the approved loopback endpoint")
        if client.trust_env or client.follow_redirects:
            raise LocalAbort("local client must ignore environment settings and never follow redirects")
        self.client = client
        self.deadline = deadline or Deadline(None)

    def _send(self, method: str, path: str, body: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        try:
            response = self.client.request(method, path, json=body,
                                           timeout=httpx.Timeout(timeout, connect=min(CONNECT_TIMEOUT_SECONDS, timeout)))
        except httpx.TimeoutException as exc:
            raise AIProviderError("The local engine did not respond in time.") from exc
        except httpx.HTTPError as exc:
            raise AIProviderError("Could not reach the local engine.") from exc
        if 300 <= response.status_code < 400:
            raise LocalAbort(f"unexpected redirect (HTTP {response.status_code}) from the local engine")
        if response.status_code != 200:
            error = AIProviderError(f"The local engine returned an error (HTTP {response.status_code}).")
            error.http_status = response.status_code  # type: ignore[attr-defined]
            error.body = response.text[:500]  # type: ignore[attr-defined]
            raise error
        try:
            data = response.json()
        except ValueError as exc:
            raise AIProviderError("The local engine sent a response that is not JSON.") from exc
        if not isinstance(data, dict):
            raise AIProviderError("The local engine sent a response that is not a JSON object.")
        return data

    def version(self) -> dict[str, Any]:
        return self._send("GET", "/api/version", None, CONNECT_TIMEOUT_SECONDS * 2)

    def tags(self) -> dict[str, Any]:
        return self._send("GET", "/api/tags", None, CONNECT_TIMEOUT_SECONDS * 2)

    def running(self) -> dict[str, Any]:
        return self._send("GET", "/api/ps", None, CONNECT_TIMEOUT_SECONDS * 2)

    def chat(self, body: dict[str, Any]) -> ChatResult:
        timeout = self.deadline.call_budget()
        try:
            data = self._send("POST", "/api/chat", body, timeout)
        except AIProviderError as exc:
            status = getattr(exc, "http_status", None)
            text = str(getattr(exc, "body", "")).lower()
            if status == 400 and isinstance(body.get("format"), dict) and ("format" in text or "schema" in text):
                # L1-U3: never downgrade from schema-constrained output during a run.
                raise LocalAbort(f"the engine rejected the schema format: {text[:200]}") from exc
            raise
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise AIProviderError("The local engine response has no message content.")
        telemetry: dict[str, Any] = {}
        unavailable: list[dict[str, str]] = []
        for name in TELEMETRY_FIELDS:
            value = data.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                telemetry[name] = value
            else:
                unavailable.append({"field": name, "reason": "not reported by the engine" if value is None
                                    else f"unexpected value type {type(value).__name__}"})
        done_reason = data.get("done_reason") if isinstance(data.get("done_reason"), str) else None
        if done_reason is None:
            unavailable.append({"field": "done_reason", "reason": "not reported by the engine"})
        served = data.get("model") if isinstance(data.get("model"), str) else None
        return ChatResult(content, served, done_reason, telemetry, unavailable, _sha256(body))


@dataclass
class LocalRecorder:
    """Collects one CallRecord per model call; ``iterate`` reads ``records`` for abort rules."""

    records: list[CallRecord] = field(default_factory=list)
    item_id: str = ""


class LocalProvider:
    """DataPilot's ``AIProvider`` contract over the local engine, recording every call."""

    def __init__(self, engine: LocalEngine, recorder: LocalRecorder, format_mode: str,
                 annotate: Callable[[list[dict[str, Any]], ChatResult | None], dict[str, Any]] | None = None) -> None:
        if format_mode not in FORMAT_MODES:
            raise ValueError(f"unknown format mode {format_mode!r}")
        self.engine = engine
        self.recorder = recorder
        self.format_mode = format_mode
        # Optional per-call hook (used for input completeness); returns extra params to record.
        self.annotate = annotate

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        body = request_body(system, user_message, schema, self.format_mode)
        record = CallRecord(
            item_id=self.recorder.item_id, phase="sql" if schema is SQL_RESPONSE_SCHEMA else "explanation",
            requested_model=MODEL, prompt_sha256=_sha256(body), reserved_usd="0", charged_usd="0",
            cost_note=COST_NOTE,
            params={"requested": {"options": dict(OPTIONS), "keep_alive": KEEP_ALIVE, "format_mode": self.format_mode,
                                  "timeout_seconds_cap": CALL_TIMEOUT_SECONDS}},
        )
        self.recorder.records.append(record)
        start = time.monotonic()
        result: ChatResult | None = None
        try:
            result = self.engine.chat(body)
            record.served_model = result.served_model
            record.stop_reason = result.done_reason
            record.model_mismatch = result.served_model != MODEL
            tel = result.telemetry
            if "prompt_eval_count" in tel and "eval_count" in tel:
                record.usage = {"input_tokens": tel["prompt_eval_count"], "output_tokens": tel["eval_count"],
                                "cached_input_tokens": tel.get("prompt_eval_cached_count")}
            record.params["telemetry"] = tel
            record.params["telemetry_unavailable"] = result.unavailable
            if record.model_mismatch:
                raise LocalAbort(f"model mismatch: requested {MODEL}, engine answered as {result.served_model!r}")
            if result.done_reason == "length":
                raise AIResponseError("The local model's response was cut off at the output limit.")
            return parse_json_object(result.content)
        except (AIProviderError, AIResponseError) as exc:
            record.error_class = type(exc).__name__
            record.http_status = getattr(exc, "http_status", None)
            raise
        except (LocalAbort, KeyboardInterrupt) as exc:
            record.error_class = type(exc).__name__
            raise
        finally:
            record.latency_seconds = round(time.monotonic() - start, 3)
            if self.annotate is not None:
                record.params.update(self.annotate(body["messages"], result))
