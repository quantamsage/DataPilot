"""Local Ollama client and provider, tested against a mock HTTP transport only.

No test opens a socket (the evaluation conftest refuses any connection) and none
reaches a real engine.
"""

import json
from typing import Any

import httpx
import pytest

from app.services.ai_provider import AIProviderError, AIResponseError
from app.services.analysis_pipeline import (
    EXPLANATION_RESPONSE_SCHEMA,
    SQL_RESPONSE_SCHEMA,
)
from evals import local_provider as lp
from evals.local_provider import (
    ENDPOINT,
    MODEL,
    OPTIONS,
    Deadline,
    DeadlineReached,
    LocalAbort,
    LocalEngine,
    LocalProvider,
    LocalRecorder,
    make_client,
    request_body,
)

SQL_REPLY = {"answerable": True, "sql": "SELECT COUNT(*) AS n FROM dataset", "reason": "count rows"}


def chat_response(content: Any = SQL_REPLY, **overrides: Any) -> dict[str, Any]:
    body = {
        "model": MODEL, "created_at": "2026-12-18T00:00:00Z",
        "message": {"role": "assistant", "content": json.dumps(content) if not isinstance(content, str) else content},
        "done": True, "done_reason": "stop", "total_duration": 2_000_000_000, "load_duration": 1_000_000,
        "prompt_eval_count": 900, "prompt_eval_cached_count": 0, "prompt_eval_duration": 1_500_000_000,
        "eval_count": 40, "eval_duration": 400_000_000,
    }
    body.update(overrides)
    return {k: v for k, v in body.items() if v is not ...}


class Engine:
    """A scripted engine behind httpx.MockTransport; keeps every request it saw."""

    def __init__(self, *responses: httpx.Response | dict[str, Any]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.responses.pop(0)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    def provider(self, format_mode: str = "schema", deadline: Deadline | None = None,
                 annotate=None) -> tuple[LocalProvider, LocalRecorder]:
        recorder = LocalRecorder(item_id="core-001")
        engine = LocalEngine(make_client(httpx.MockTransport(self)), deadline)
        return LocalProvider(engine, recorder, format_mode, annotate), recorder


def test_client_is_fixed_to_loopback_without_environment_or_redirects() -> None:
    client = make_client()
    assert str(client.base_url).rstrip("/") == ENDPOINT == "http://127.0.0.1:11434"
    assert client.trust_env is False
    assert client.follow_redirects is False


def test_proxy_environment_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("OLLAMA_HOST", "remote.invalid:11434")
    engine = Engine(chat_response())
    provider, _ = engine.provider()
    provider.complete_json("system", "question", SQL_RESPONSE_SCHEMA)
    assert str(engine.requests[0].url) == "http://127.0.0.1:11434/api/chat"


@pytest.mark.parametrize("client", [
    httpx.Client(base_url="http://192.0.2.1:11434", trust_env=False, follow_redirects=False),
    httpx.Client(base_url=ENDPOINT, trust_env=True, follow_redirects=False),
    httpx.Client(base_url=ENDPOINT, trust_env=False, follow_redirects=True),
])
def test_engine_refuses_any_other_client(client: httpx.Client) -> None:
    with pytest.raises(LocalAbort):
        LocalEngine(client)


def test_no_endpoint_or_model_override_exists() -> None:
    import inspect
    for fn in (make_client, LocalEngine.__init__, LocalProvider.__init__, request_body):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"endpoint", "base_url", "host", "url", "model"}, fn


def test_request_shape_in_schema_mode() -> None:
    engine = Engine(chat_response())
    provider, _ = engine.provider("schema")
    assert provider.complete_json("SYSTEM TEXT", "USER TEXT", SQL_RESPONSE_SCHEMA) == SQL_REPLY
    request = engine.requests[0]
    body = json.loads(request.content)
    assert request.method == "POST" and request.url.path == "/api/chat"
    assert body == {
        "model": MODEL, "stream": False, "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1024},
        "messages": [{"role": "system", "content": "SYSTEM TEXT"}, {"role": "user", "content": "USER TEXT"}],
        "format": SQL_RESPONSE_SCHEMA,
    }


def test_json_mode_puts_the_schema_in_the_user_text_and_asks_for_json() -> None:
    engine = Engine(chat_response())
    provider, _ = engine.provider("json")
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    body = json.loads(engine.requests[0].content)
    assert body["format"] == "json"
    user = body["messages"][1]["content"]
    assert user.startswith("U" + lp.JSON_MODE_INSTRUCTION)
    assert json.loads(user[len("U" + lp.JSON_MODE_INSTRUCTION):]) == SQL_RESPONSE_SCHEMA


def test_unknown_format_mode_is_refused() -> None:
    with pytest.raises(ValueError):
        Engine().provider("text")


def test_call_record_carries_telemetry_and_zero_cost() -> None:
    engine = Engine(chat_response())
    provider, recorder = engine.provider()
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    [record] = recorder.records
    assert record.item_id == "core-001" and record.phase == "sql"
    assert record.served_model == MODEL and record.model_mismatch is False
    assert record.stop_reason == "stop"
    assert record.usage == {"input_tokens": 900, "output_tokens": 40, "cached_input_tokens": 0}
    assert record.charged_usd == "0" and record.reserved_usd == "0" and "no API charge" in record.cost_note
    assert record.params["requested"]["options"] == OPTIONS
    assert record.params["telemetry"]["eval_duration"] == 400_000_000
    assert record.params["telemetry_unavailable"] == []
    assert record.error_class is None and record.latency_seconds is not None


def test_cached_tokens_are_recorded_separately_and_not_added_to_the_input_total() -> None:
    # S3A-1: the engine's prompt_eval_count already includes the cached part; usage (manifests,
    # reports and metrics read it) keeps the total as reported and the cached part beside it.
    engine = Engine(chat_response(prompt_eval_count=900, prompt_eval_cached_count=850))
    provider, recorder = engine.provider()
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    [record] = recorder.records
    assert record.usage == {"input_tokens": 900, "output_tokens": 40, "cached_input_tokens": 850}
    assert record.params["telemetry"]["prompt_eval_cached_count"] == 850
    assert len(record.prompt_sha256) == 64


def test_explanation_phase_is_recorded() -> None:
    engine = Engine(chat_response({"explanation": "There are 3 rows.", "chart": None}))
    provider, recorder = engine.provider()
    provider.complete_json("S", "U", EXPLANATION_RESPONSE_SCHEMA)
    assert recorder.records[0].phase == "explanation"


def test_missing_telemetry_is_listed_never_invented() -> None:
    engine = Engine(chat_response(prompt_eval_count=..., eval_duration=..., done_reason=...))
    provider, recorder = engine.provider()
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    record = recorder.records[0]
    assert record.usage is None  # needs both token counts; nothing is estimated
    missing = {u["field"] for u in record.params["telemetry_unavailable"]}
    assert missing == {"prompt_eval_count", "eval_duration", "done_reason"}
    assert "prompt_eval_count" not in record.params["telemetry"]
    assert record.stop_reason is None


def test_model_mismatch_aborts_the_run_after_recording() -> None:
    engine = Engine(chat_response(model="qwen2.5-coder:3b-cloud"))
    provider, recorder = engine.provider()
    with pytest.raises(LocalAbort, match="model mismatch"):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    record = recorder.records[0]
    assert record.model_mismatch is True and record.served_model == "qwen2.5-coder:3b-cloud"
    assert record.error_class == "LocalAbort"


def test_interrupted_call_is_marked_on_its_record() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt

    recorder = LocalRecorder()
    provider = LocalProvider(LocalEngine(make_client(httpx.MockTransport(handler))), recorder, "schema")
    with pytest.raises(KeyboardInterrupt):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert recorder.records[0].error_class == "KeyboardInterrupt"


def test_local_abort_passes_through_ordinary_exception_handlers() -> None:
    try:
        try:
            raise LocalAbort("stop")
        except Exception:  # noqa: BLE001 - this is what the pipeline and runner do
            pytest.fail("LocalAbort must not be caught by `except Exception`")
    except LocalAbort:
        pass


def test_output_cut_off_is_a_response_error() -> None:
    engine = Engine(chat_response(done_reason="length"))
    provider, recorder = engine.provider()
    with pytest.raises(AIResponseError, match="cut off"):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert recorder.records[0].error_class == "AIResponseError"


def test_invalid_json_content_records_the_error_class() -> None:
    engine = Engine(chat_response("not json at all"))
    provider, recorder = engine.provider()
    with pytest.raises(AIResponseError):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert recorder.records[0].error_class == "AIResponseError"


@pytest.mark.parametrize(("response", "status"), [
    (httpx.Response(500, text="boom"), 500),
    (httpx.Response(404, json={"error": "model not found"}), 404),
    (httpx.Response(200, text="<html>not json</html>"), None),
    (httpx.Response(200, json=["not", "an", "object"]), None),
    (httpx.Response(200, json={"model": MODEL, "done": True}), None),  # no message
])
def test_engine_errors_are_provider_errors(response: httpx.Response, status: int | None) -> None:
    engine = Engine(response)
    provider, recorder = engine.provider()
    with pytest.raises(AIProviderError):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert recorder.records[0].error_class == "AIProviderError"
    assert recorder.records[0].http_status == status


def test_transport_failure_and_timeout_are_provider_errors() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    for handler in (refuse, slow):
        recorder = LocalRecorder()
        provider = LocalProvider(LocalEngine(make_client(httpx.MockTransport(handler))), recorder, "schema")
        with pytest.raises(AIProviderError):
            provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
        assert recorder.records[0].http_status is None  # counts as infrastructure


def test_redirect_is_never_followed_and_aborts() -> None:
    engine = Engine(httpx.Response(307, headers={"location": "https://ollama.invalid/api/chat"}))
    provider, _ = engine.provider()
    with pytest.raises(LocalAbort, match="redirect"):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert len(engine.requests) == 1


def test_schema_rejection_aborts_instead_of_falling_back_to_json() -> None:
    engine = Engine(httpx.Response(400, json={"error": "invalid format: json schema not supported"}))
    provider, _ = engine.provider("schema")
    with pytest.raises(LocalAbort, match="schema format"):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert len(engine.requests) == 1  # no second, downgraded request


def test_other_bad_requests_stay_provider_errors() -> None:
    engine = Engine(httpx.Response(400, json={"error": "messages must not be empty"}))
    provider, _ = engine.provider("schema")
    with pytest.raises(AIProviderError):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)


def test_call_timeout_is_cut_to_the_remaining_run_time() -> None:
    now = [100.0]
    deadline = Deadline(at=130.0, clock=lambda: now[0])
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json=chat_response())

    provider = LocalProvider(LocalEngine(make_client(httpx.MockTransport(handler)), deadline), LocalRecorder(), "schema")
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert seen[0]["read"] == pytest.approx(30.0)
    assert seen[0]["connect"] == pytest.approx(5.0)


def test_no_call_starts_after_the_deadline() -> None:
    now = [200.0]
    deadline = Deadline(at=200.5, clock=lambda: now[0])
    engine = Engine(chat_response())
    provider, _ = engine.provider(deadline=deadline)
    with pytest.raises(DeadlineReached):
        provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert engine.requests == []


def test_deadline_without_limit_uses_the_per_call_timeout() -> None:
    assert Deadline(None).call_budget() == lp.CALL_TIMEOUT_SECONDS
    assert Deadline.after(1000, clock=lambda: 0.0).call_budget() == lp.CALL_TIMEOUT_SECONDS


def test_annotation_hook_receives_the_exact_messages_sent() -> None:
    seen: list[Any] = []

    def annotate(messages, result):
        seen.append((messages, result.served_model if result else None))
        return {"input_completeness": {"state": "input_completeness_unverified"}}

    engine = Engine(chat_response())
    provider, recorder = engine.provider(annotate=annotate)
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    assert seen == [(json.loads(engine.requests[0].content)["messages"], MODEL)]
    assert recorder.records[0].params["input_completeness"]["state"] == "input_completeness_unverified"


def test_metadata_endpoints_use_get_and_never_run_the_model() -> None:
    engine = Engine({"version": "0.40.23"}, {"models": []}, {"models": []})
    local = LocalEngine(make_client(httpx.MockTransport(engine)))
    assert local.version() == {"version": "0.40.23"}
    local.tags()
    local.running()
    assert [(r.method, r.url.path) for r in engine.requests] == [
        ("GET", "/api/version"), ("GET", "/api/tags"), ("GET", "/api/ps")]
