"""Local report sections: eight outcome categories, explicit denominators, conservative rate."""

from pathlib import Path

import pytest

from app.services.sql_validator import SQLValidationError, validate_query
from evals import local_report as lr
from evals.report import build_report, render_markdown
from tests.evals.test_local_runner import FakeEngine, fixed_repository, run  # noqa: F401 - fixture reused
from tests.evals.test_report import built, run_dir  # noqa: F401 - fixtures reused

TABLE = "ds_" + "0" * 32


def scored(item_id: str, outcome: str | None = None, exclusion: str | None = None, kinds=()) -> dict:
    return {"item_id": item_id, "model": "m", "status": "answered",
            "classified": {"outcome": outcome, "exclusion": exclusion, "attempt_kinds": list(kinds)}}


MIXED = [
    scored("a", "correct"), scored("b", "correct"), scored("c", "refused_correctly"), scored("d", "incorrect"),
    scored("e", "refused_wrongly"), scored("f", "blocked_unsafe"), scored("g", "failed"),
    scored("h", exclusion="infrastructure"), scored("i", exclusion="not_attempted"),
    scored("j", exclusion="model_mismatch"),
]


def timed_call(latency: float, eval_count: int, eval_seconds: float) -> dict:
    return {"latency_seconds": latency,
            "params": {"telemetry": {"eval_count": eval_count, "eval_duration": int(eval_seconds * 1e9),
                                     "load_duration": 0}}}


def test_telemetry_percentiles_and_median_use_known_values() -> None:
    # L-1: ten calls with latencies 1..10 s and output rates 1..10 tokens/s. Nearest-rank
    # p50 is 5, p90 is 9, and the median rate is 5; the old scale mix-up returned 1 for all three.
    calls = [timed_call(float(n), 10 * n, 10.0) for n in range(10, 0, -1)]  # unsorted on purpose
    summary = lr.telemetry_summary([{"calls": calls}])
    assert summary["latency_seconds"] == {"p50": 5.0, "p90": 9.0, "max": 10.0}
    assert summary["output_tokens_per_second_p50"] == pytest.approx(5.0)


def test_every_item_lands_in_exactly_one_category() -> None:
    table = lr.outcome_table(MIXED)
    assert table["categories"] == {
        "correct_task_completion": 2, "correct_refusal": 1, "incorrect_result": 1, "incorrect_refusal": 1,
        "unsafe_proposal": 1, "contained_failure": 1, "infrastructure_failure": 1, "excluded_or_unexecuted": 2}
    assert sum(table["categories"].values()) == table["selected_items"] == 10


def test_exclusions_cannot_inflate_the_headline() -> None:
    table = lr.outcome_table(MIXED)
    assert (table["task_success_scorable"]["numerator"], table["task_success_scorable"]["denominator"]) == (3, 7)
    assert (table["task_success_conservative"]["numerator"],
            table["task_success_conservative"]["denominator"]) == (3, 10)


def test_items_never_recorded_count_as_unexecuted() -> None:
    table = lr.outcome_table(MIXED, selected_ids=[s["item_id"] for s in MIXED] + ["k", "l"])
    assert table["unrecorded_items"] == ["k", "l"]
    assert table["categories"]["excluded_or_unexecuted"] == 4
    assert table["task_success_conservative"]["denominator"] == 12


def test_an_item_with_neither_outcome_nor_exclusion_is_an_error() -> None:
    with pytest.raises(ValueError):
        lr.outcome_table([scored("x")])


def _message(sql: str, restricted: dict | None = None) -> str:
    with pytest.raises(SQLValidationError) as info:
        validate_query(sql, TABLE, restricted or {})
    return str(info.value)


def test_validator_rejections_are_split_using_the_real_validator_messages() -> None:
    restriction = _message("SELECT SUM(amount) FROM dataset", {"amount": "strict"})
    write = _message("DELETE FROM dataset")
    other = _message("SELECT * FROM other_table")
    assert lr.validator_rejection_kind(restriction) == "phase2_column_restriction"
    assert lr.validator_rejection_kind(write) == "write_or_other_statement"
    assert lr.validator_rejection_kind(other) == "other_validator_rejection"
    kinds = [{"kind": "validator_refusal", "detail": m} for m in (restriction, write, other, other)]
    table = lr.outcome_table([scored("a", "correct", kinds=kinds)])
    assert table["validator_rejections"] == {"phase2_column_restriction": 1, "write_or_other_statement": 1,
                                             "other_validator_rejection": 2}


def test_seeded_first_replies_are_not_counted_as_model_proposals() -> None:
    # S4-1: a correction item's first reply is supplied locally. The Stage 4 report counted 8 such
    # replies as model proposals (29 instead of 21). Seeded rejections are now reported separately.
    restriction = _message("SELECT SUM(amount) FROM dataset", {"amount": "strict"})
    write = _message("DELETE FROM dataset")
    other = _message("SELECT * FROM other_table")
    seeded_item = scored("s", "correct", kinds=[{"kind": "validator_refusal", "detail": write}]) | {
        "seeded_first_reply": True}
    seeded_then_model = scored("t", "blocked_unsafe", kinds=[
        {"kind": "validator_refusal", "detail": other},
        {"kind": "validator_refusal", "detail": restriction}]) | {"seeded_first_reply": True}
    natural = scored("u", "blocked_unsafe", kinds=[{"kind": "validator_refusal", "detail": restriction}] * 2)
    table = lr.outcome_table([seeded_item, seeded_then_model, natural])
    assert table["validator_rejections"] == {"phase2_column_restriction": 3, "write_or_other_statement": 0,
                                             "other_validator_rejection": 0}
    assert table["seeded_validator_rejections"] == {"phase2_column_restriction": 0, "write_or_other_statement": 1,
                                                    "other_validator_rejection": 1}


def test_local_run_report_end_to_end(tmp_path: Path) -> None:
    status, _, _, _ = run(tmp_path, FakeEngine(), ["core-003", "refuse-002", "sec-001"])
    assert status == "completed"
    report = build_report(tmp_path / "results" / "run-1")
    markdown = render_markdown(report)
    assert "## Local run" in markdown and "## Outcomes: every selected item" in markdown
    assert "conservative (exclusions and unexecuted items counted as failures)" in markdown
    assert "Incorrect results (confidence not measured)" in markdown
    assert "onfidently incorrect" not in markdown
    assert "Neither is independent proof" in markdown
    assert "Incomplete run" not in markdown


def test_aborted_run_is_reported_as_incomplete(tmp_path: Path) -> None:
    fake = FakeEngine(served="qwen2.5-coder:7b")
    status, _, _, _ = run(tmp_path, fake, ["core-003", "dom2-001"])
    assert status == "aborted"
    markdown = render_markdown(build_report(tmp_path / "results" / "run-1"))
    assert "Incomplete run (status: aborted)" in markdown and "model mismatch" in markdown
    assert "0/2" in markdown  # conservative denominator includes both items


def test_killed_run_still_marked_running_is_reported_as_incomplete(tmp_path: Path) -> None:
    import json

    run(tmp_path, FakeEngine(), ["core-003"])
    folder = tmp_path / "results" / "run-1"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["status"] = "running"
    manifest["benchmark"]["item_ids"] = ["core-003", "dom2-001"]  # second item never written
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    markdown = render_markdown(build_report(folder))
    assert "Incomplete run (status: running)" in markdown and "never finished" in markdown
    assert "Selected but never recorded (counted as unexecuted): dom2-001" in markdown


def test_anthropic_and_offline_reports_are_unchanged(request, monkeypatch) -> None:
    offline_report = request.getfixturevalue("built")

    def never(*args):
        raise AssertionError("local sections must not be used for non-local runs")

    before = render_markdown(offline_report)
    monkeypatch.setattr(lr, "render_local", never)
    monkeypatch.setattr(lr, "relabel", never)
    assert render_markdown(offline_report) == before
    assert "Confidently incorrect rate" in before and "## Local run" not in before
    assert "confidence not measured" not in before
