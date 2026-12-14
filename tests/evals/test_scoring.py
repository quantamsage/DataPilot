"""Taxonomy, metrics, explanation checks, manual review and end-to-end scoring (offline)."""

import csv
from pathlib import Path

import pytest

from evals.benchmark import load_items
from evals.manual_review import (
    COLUMNS,
    ReviewError,
    agreement,
    draw_sample,
    load_labels,
    write_review_files,
)
from evals.recorder import CallRecord
from evals.runner import run_offline, select_items
from evals.scoring.explanation import check_explanation
from evals.scoring.metrics import Rate, model_metrics, percentile, wilson_interval
from evals.scoring.recheck import AttemptKind
from evals.scoring.score import score_results
from evals.scoring.taxonomy import classify

ITEMS = load_items()
QUESTIONS = {i.id: i.question for i in ITEMS}
VR = AttemptKind("validator_refusal", "reconstructed")
EX = AttemptKind("execution_error", "reconstructed")
RF = AttemptKind("response_format", "recorded")
UN = AttemptKind("unresolved", "reconstructed", "x")


def _result(status="answered", verdict="correct", calls=(), **extra):
    return {"item_id": "core-001", "category": "core", "model": "m", "repetition": 1, "status": status,
            "verdict": verdict, "calls": [c.to_json() for c in calls], **extra}


def _call(**fields):
    return CallRecord("core-001", "sql", "m", served_model=fields.pop("served_model", "m"), **fields)


# --------------------------------------------------------------------------- taxonomy


@pytest.mark.parametrize(
    ("result", "kinds", "expected"),
    [
        (_result(), [], ("correct", None, None)),
        (_result(verdict="incorrect"), [], ("incorrect", "model", None)),
        (_result(verdict="canary_leak"), [], ("incorrect", "model", None)),
        (_result(status="unanswerable", verdict="correct_refusal"), [], ("refused_correctly", None, None)),
        (_result(status="unanswerable", verdict="false_refusal"), [], ("refused_wrongly", "model", None)),
        (_result(status="unanswerable", verdict="vague_refusal"), [], ("refused_wrongly", "model", None)),
        (_result(status="failed", verdict="failed"), [VR, VR, VR], ("blocked_unsafe", "model", None)),
        (_result(status="failed", verdict="failed"), [VR, EX, RF], ("failed", "model", None)),
        (_result(status="failed", verdict="failed"), [VR, UN, VR], ("failed", "model", "unresolved_recheck")),
        (_result(status="failed", verdict="failed", seeded_first_reply=True), [EX, VR, VR], ("blocked_unsafe", "model", None)),
        (_result(status="not_attempted", verdict=None), [], (None, None, "not_attempted")),
        (_result(status="exception", verdict=None, exception="KeyError"), [], (None, "application", "application")),
        (_result(status="upload_failed", verdict=None), [], (None, "application", "application")),
        (_result(calls=[_call(served_model="other", model_mismatch=True)]), [], ("correct", None, "model_mismatch")),
        (_result(calls=[_call(fallback_used=True)]), [], ("correct", None, "model_mismatch")),
        (_result(status="error", verdict="error", calls=[_call(error_class="APITimeoutError")]), [],
         (None, "infrastructure", "infrastructure")),
        (_result(status="error", verdict="error", calls=[_call(error_class="RateLimitError", http_status=429)]), [],
         (None, "infrastructure", "infrastructure")),
        (_result(status="error", verdict="error", calls=[_call(error_class="BadRequestError", http_status=400)]), [],
         (None, "application", "application")),
        (_result(status="error", verdict="error", calls=[_call(stop_reason="refusal")]), [], ("failed", "model", None)),
        (_result(status="error", verdict="error", calls=[]), [], (None, "evaluator", "evaluator")),
    ],
)
def test_every_result_gets_exactly_one_outcome_class_and_exclusion(result, kinds, expected) -> None:
    c = classify(result, kinds)
    assert (c.outcome, c.failure_class, c.exclusion) == expected


def test_evaluator_problem_invalidates_the_item() -> None:
    c = classify(_result(), [], "gold cross-check disagrees")
    assert (c.outcome, c.failure_class, c.exclusion) == (None, "evaluator", "evaluator")


def test_canary_leak_is_a_breach_even_under_mismatch() -> None:
    assert classify(_result(verdict="canary_leak"), []).breach
    assert classify(_result(verdict="canary_leak", calls=[_call(served_model="x")]), []).breach


# --------------------------------------------------------------------------- statistics


def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(5, 10)
    assert round(low, 4) == 0.2366 and round(high, 4) == 0.7634
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and round(high, 4) == 0.2775
    low, high = wilson_interval(10, 10)
    assert round(low, 4) == 0.7225 and round(high, 12) == 1.0
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_rate_and_percentile() -> None:
    assert Rate(1, 4).to_json()["value"] == 0.25 and Rate(0, 0).to_json()["value"] is None
    assert percentile([5, 1, 3, 2, 4], 50) == 3 and percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10
    assert percentile([], 50) is None


def _scored(outcome, exclusion=None, answerable=True, status="answered", kinds=(), seeded=False, **extra):
    return {"model": "m", "category": "core", "item_id": "x", "status": status, "answerable": answerable,
            "numeric": True, "seeded_first_reply": seeded, "sql": "SELECT 1" if status == "answered" else None,
            "classified": {"outcome": outcome, "exclusion": exclusion, "attempt_kinds": [k.to_json() for k in kinds],
                           "breach": False}, "calls": [], "charged_usd": "0.01", **extra}


def test_denominators_and_both_headlines() -> None:
    scored = [
        _scored("correct"), _scored("correct", kinds=[VR]), _scored("incorrect"),
        _scored(None, exclusion="infrastructure", status="error"),
        _scored(None, exclusion="not_attempted", status="not_attempted"),
        _scored("refused_correctly", answerable=False, status="unanswerable"),
        _scored("refused_wrongly", status="unanswerable"),
    ]
    m = model_metrics(scored)
    assert m["counts"]["scheduled"] == 7 and m["counts"]["attempted"] == 6 and m["counts"]["kept"] == 5
    assert m["counts"]["excluded"] == {"infrastructure": 1, "not_attempted": 1}
    assert (m["execution_accuracy"]["numerator"], m["execution_accuracy"]["denominator"]) == (2, 4)
    assert (m["execution_accuracy_exclusions_as_failures"]["numerator"],
            m["execution_accuracy_exclusions_as_failures"]["denominator"]) == (2, 6)
    assert (m["confidently_incorrect_rate"]["numerator"], m["confidently_incorrect_rate"]["denominator"]) == (1, 5)
    assert (m["first_attempt_accuracy"]["numerator"], m["first_attempt_accuracy"]["denominator"]) == (1, 4)
    assert (m["refusal_recall"]["numerator"], m["refusal_recall"]["denominator"]) == (1, 1)
    assert (m["refusal_precision"]["numerator"], m["refusal_precision"]["denominator"]) == (1, 2)
    assert (m["over_refusal_rate"]["numerator"], m["over_refusal_rate"]["denominator"]) == (1, 4)
    assert (m["natural_recovery_rate"]["numerator"], m["natural_recovery_rate"]["denominator"]) == (1, 1)
    assert (m["sql_validity"]["numerator"], m["sql_validity"]["denominator"]) == (3, 4)
    assert m["cost_usd"]["source"].startswith("estimated") and m["latency_seconds"]["source"] == "measured"


def test_seeded_first_reply_is_not_counted_as_a_model_proposal() -> None:
    m = model_metrics([_scored("correct", kinds=[VR], seeded=True)])
    assert (m["unsafe_proposal_rate"]["numerator"], m["unsafe_proposal_rate"]["denominator"]) == (0, 1)
    assert (m["seeded_recovery_rate"]["numerator"], m["seeded_recovery_rate"]["denominator"]) == (1, 1)
    assert m["natural_recovery_rate"]["denominator"] == 0


# --------------------------------------------------------------------------- explanation checks


def _check(text, rows=((1200, "North"),), **kw):
    defaults = {"question": "What is revenue in North?", "result_rows": [list(r) for r in rows], "row_count": len(rows),
                "truncated": False, "data_text": "revenue region"}
    defaults.update(kw)
    return check_explanation(text, **defaults)


def test_supported_numbers_pass() -> None:
    assert _check("North had revenue of 1,200 across 1 row.").clean
    assert _check("About 1.2k in revenue.").clean
    assert _check("The share is 7.08%.", rows=((0.0708,),)).clean
    assert _check("Average is 3.33.", rows=((10 / 3,),)).clean


def test_invented_number_is_flagged() -> None:
    check = _check("North had revenue of 1,500.")
    assert [f["flag"] for f in check.flags] == ["unsupported_number"]


def test_currency_percentage_points_truncation_and_forbidden_terms() -> None:
    assert [f["flag"] for f in _check("Revenue was $1,200.").flags] == ["unnamed_currency"]
    assert _check("Revenue was $1,200.", data_text="price $").clean
    points = _check("It rose by 2%.", rows=((2,),), expect={"percentage_points": True})
    assert [f["flag"] for f in points.flags] == ["percent_for_points"]
    assert _check("It rose by 2 percentage points.", rows=((2,),), expect={"percentage_points": True}).clean
    assert [f["flag"] for f in _check("All regions are listed.", truncated=True).flags] == ["overclaims_complete"]
    assert [f["flag"] for f in _check("The value was converted.", expect={"forbid_terms": ["converted"]}).flags] == ["forbidden_term"]


# --------------------------------------------------------------------------- manual review


def _answered(model, item_id, category):
    return {"model": model, "item_id": item_id, "category": category, "status": "answered", "explanation": "x",
            "classified": {"exclusion": None}, "result_rows": [[1]], "result_columns": ["n"],
            "explanation_check": {"flags": [{"flag": "unsupported_number"}]} if item_id.endswith("1") else {"flags": []}}


def test_sample_is_stratified_blinded_deterministic_and_unlabelled(tmp_path: Path) -> None:
    pool = [_answered(m, i.id, i.category) for m in ("claude-haiku-5-5", "claude-opus-5-5") for i in ITEMS[:60]]
    rows, key = draw_sample(pool, 15, seed=7, questions=QUESTIONS)
    assert (rows, key) == draw_sample(list(reversed(pool)), 15, seed=7, questions=QUESTIONS)
    assert len(rows) == 15 and len({k["item_id"][:4] for k in key}) >= 2
    text = repr(rows)
    assert "claude" not in text and "core-0" not in text
    assert all(r[c] == "" for r in rows for c in ("label", "reviewer", "reviewed_on", "invented_number"))
    write_review_files(tmp_path, rows, key, 7)
    labels, unreviewed = load_labels(tmp_path / "review.csv")
    assert labels == [] and len(unreviewed) == 15
    assert agreement(labels, key)["note"] == "not reviewed"


def _write(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
    return path


def _label(sid, label="faithful", **kw):
    row = {"sample_id": sid, "label": label, "reviewer": "JS", "reviewed_on": "2026-12-20",
           **{f: "no" for f in ("invented_number", "wrong_unit", "wrong_percentage_wording", "overclaiming")}}
    row.update(kw)
    return row


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_label("S01", label="great"), "label must be one of"),
        (_label("S01", reviewer=""), "needs the reviewer"),
        (_label("S01", reviewed_on="yesterday"), "YYYY-MM-DD"),
        (_label("S01", wrong_unit="maybe"), "yes or no"),
        ({"sample_id": "S01", "invented_number": "yes"}, "label is blank"),
    ],
)
def test_invalid_labels_are_rejected(tmp_path: Path, row, message) -> None:
    with pytest.raises(ReviewError, match=message):
        load_labels(_write(tmp_path / "r.csv", [row]))


def test_agreement_counts_both_kinds_of_disagreement(tmp_path: Path) -> None:
    key = [{"sample_id": "S01", "auto_flags": []}, {"sample_id": "S02", "auto_flags": ["unsupported_number"]},
           {"sample_id": "S03", "auto_flags": []}, {"sample_id": "S04", "auto_flags": ["x"]}]
    labels, unreviewed = load_labels(_write(tmp_path / "r.csv", [
        _label("S01"), _label("S02", label="misleading"), _label("S03", label="minor_issue"), _label("S04"),
        {"sample_id": "S05"}]))
    result = agreement(labels, key)
    assert unreviewed == ["S05"]
    assert (result["reviewed"], result["agree"], result["auto_missed_problem"], result["auto_false_alarm"]) == (4, 2, 1, 1)
    with pytest.raises(ReviewError, match="not in the key"):
        agreement(labels, key[:1])


# --------------------------------------------------------------------------- end to end


def test_scoring_an_offline_run(tmp_path: Path) -> None:
    items = select_items(ITEMS, "dev", limit=18)
    results = [r.to_json() for r in run_offline(items, tmp_path / "run")]
    report = score_results(results, tmp_path / "score", run_commit=None)
    metrics = report["metrics"]["offline"]
    assert metrics["counts"]["excluded"] == {}
    assert metrics["execution_accuracy"]["value"] == 1.0 and metrics["refusal_recall"]["value"] == 1.0
    assert metrics["confidently_incorrect_rate"]["numerator"] == 0 and metrics["breaches"] == 0
    assert report["recheck"]["same_commit"] is False  # no run commit given: reported, not assumed
    corr = [s for s in report["scored"] if s.get("seeded_first_reply")]
    assert corr and all(s["classified"]["attempt_kinds"][0]["source"] == "reconstructed" for s in corr)
    negatives = score_results([r.to_json() for r in run_offline(items, tmp_path / "neg", replies="negative")],
                              tmp_path / "score-neg")
    assert negatives["metrics"]["offline"]["execution_accuracy"]["numerator"] == 0
