"""Input-completeness classification (addendum §E.4): three states, never inferred from telemetry alone."""

import json

import httpx
import pytest

from app.services.analysis_pipeline import SQL_RESPONSE_SCHEMA
from evals import local_context as ctx
from evals.local_context import SerializationProfile, byte_bound, classify_input
from evals.local_provider import (
    LocalEngine,
    LocalProvider,
    LocalRecorder,
    make_client,
    request_body,
)

PROFILE = SerializationProfile("probe-test", schema_format_supported=True, explicit_system_replaces_default=True,
                               schema_format_inserts_prompt_text=False)


def msgs(system: str = "S", user: str = "U") -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def test_wrapper_matches_the_pinned_chatml_template() -> None:
    rendered = (ctx.CHATML_SYSTEM_PREFIX + "S" + ctx.CHATML_END + ctx.CHATML_USER_PREFIX + "U" + ctx.CHATML_END
                + ctx.CHATML_ASSISTANT_PREFIX)
    assert rendered == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"
    assert ctx.wrapper_bytes(msgs()) == len(rendered.encode()) - 2


def test_bound_counts_every_byte_of_every_message_plus_allowances() -> None:
    base = byte_bound(msgs("", ""))
    assert byte_bound(msgs("é" * 10, "")) == base + 20  # UTF-8 bytes, not characters
    assert byte_bound(msgs("", "x" * 100)) == base + 100
    assert base >= ctx.default_system_allowance() + ctx.BOUNDARY_TOKEN_MARGIN


def test_json_mode_schema_text_is_inside_the_bound() -> None:
    schema_mode = request_body("S", "U", SQL_RESPONSE_SCHEMA, "schema")["messages"]
    json_mode = request_body("S", "U", SQL_RESPONSE_SCHEMA, "json")["messages"]
    assert byte_bound(json_mode) > byte_bound(schema_mode) + len(json.dumps(SQL_RESPONSE_SCHEMA)) - 5


def test_unestablished_serialization_is_never_verified() -> None:
    result = classify_input(msgs(), {"prompt_eval_count": 50}, profile=None)
    assert result["state"] == "input_completeness_unverified"
    assert "not established" in result["reasons"][0]


def test_established_profile_and_small_input_is_verified() -> None:
    result = classify_input(msgs(), {"prompt_eval_count": 50}, PROFILE)
    assert result["state"] == "input_verified_complete"
    assert result["usable_context_tokens"] == 8192 - 1024


def test_verification_does_not_depend_on_telemetry() -> None:
    assert classify_input(msgs(), None, PROFILE)["state"] == "input_verified_complete"
    assert classify_input(msgs(), {}, PROFILE)["state"] == "input_verified_complete"


def test_large_input_is_unverified_even_with_small_token_counts() -> None:
    big = msgs(user="x" * 8000)  # bound > 7168 although the engine claims few tokens
    result = classify_input(big, {"prompt_eval_count": 1500, "prompt_eval_cached_count": 0}, PROFILE)
    assert result["state"] == "input_completeness_unverified"
    assert "exceeds" in result["reasons"][0]


def test_reserved_output_capacity_is_part_of_the_budget() -> None:
    edge = 8192 - 1024 - byte_bound(msgs("", ""))
    assert classify_input(msgs("", "x" * edge), None, PROFILE)["state"] == "input_verified_complete"
    assert classify_input(msgs("", "x" * (edge + 1)), None, PROFILE)["state"] == "input_completeness_unverified"


@pytest.mark.parametrize(("evaluated", "cached"), [(7168, 0), (7000, 168), (8192, 0)])
def test_telemetry_at_the_usable_limit_is_detected_truncation(evaluated: int, cached: int) -> None:
    result = classify_input(msgs(), {"prompt_eval_count": evaluated, "prompt_eval_cached_count": cached}, PROFILE)
    assert result["state"] == "truncation_detected"


def test_detection_wins_even_without_a_profile() -> None:
    assert classify_input(msgs(), {"prompt_eval_count": 9000}, None)["state"] == "truncation_detected"


def test_schema_text_insertion_makes_schema_calls_unverifiable() -> None:
    inserting = SerializationProfile("p", True, True, schema_format_inserts_prompt_text=True)
    assert classify_input(msgs(), None, inserting)["state"] == "input_completeness_unverified"
    assert classify_input(msgs(), None, inserting, uses_schema_format=False)["state"] == "input_verified_complete"


def test_profile_for_another_template_is_not_trusted() -> None:
    other = SerializationProfile("p", True, True, False, template_digest="0" * 64)
    assert classify_input(msgs(), None, other)["state"] == "input_completeness_unverified"


def test_no_profile_is_pinned_until_the_probe_is_approved() -> None:
    assert ctx.ESTABLISHED_PROFILE is None
    assert ctx.format_mode(None) is None
    assert ctx.format_mode(PROFILE) == "schema"
    assert ctx.format_mode(SerializationProfile("p", False, True, False)) == "json"


def test_annotator_records_the_state_on_each_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "qwen2.5-coder:3b", "done_reason": "stop", "prompt_eval_count": 40,
                                         "eval_count": 5, "message": {"content": '{"answerable": false, "sql": "", "reason": "no"}'}})

    recorder = LocalRecorder()
    provider = LocalProvider(LocalEngine(make_client(httpx.MockTransport(handler))), recorder, "schema",
                             ctx.annotator(PROFILE, True))
    provider.complete_json("S", "U", SQL_RESPONSE_SCHEMA)
    state = recorder.records[0].params["input_completeness"]
    assert state["state"] == "input_verified_complete" and state["byte_bound"] == byte_bound(msgs())
