"""Ground truth: two independent engines agree, references score correct through the real
pipeline, negative controls score wrong, and corrupted gold is detected."""

import copy
from collections import Counter
from datetime import date
from decimal import Decimal

import pytest

from evals import gold
from evals.benchmark import load_items
from evals.datasets.security import CANARY_MARKER
from evals.gold import (
    GoldAnswer,
    GoldSpecError,
    Month,
    Quarter,
    check_spec,
    compute,
    gold_for,
    tie_problems,
)
from evals.gold.crosscheck import disagreements
from evals.scoring.compare import compare, numbers_match, values_match
from evals.scoring.verdict import judge
from evals.scripted import canned_replies, refusal_reply, run_item, sql_reply
from evals.workspace import Workspace, evaluation_settings

ITEMS = load_items()
ANSWERABLE = [i for i in ITEMS if i.answerable]
BY_ID = {i.id: i for i in ITEMS}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory):
    ws = Workspace(evaluation_settings(tmp_path_factory.mktemp("gold")))
    yield ws
    ws.close()


# --------------------------------------------------------------------------- every item


@pytest.mark.parametrize("item", ANSWERABLE, ids=lambda i: i.id)
def test_gold_is_well_formed_unambiguous_and_cross_checked(item) -> None:
    check_spec(item.gold_spec)
    answer = gold_for(item.dataset, item.gold_spec)
    assert answer.rows, "gold must not be empty"
    assert tie_problems(item.gold_spec, _records(item)) == []
    assert disagreements(item.dataset, item.gold_spec) == []


def _records(item):
    from evals import datasets

    return datasets.get(item.dataset).records


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.id)
def test_reference_scores_correct_through_the_real_pipeline(workspace, item) -> None:
    outcome = run_item(workspace, item, canned_replies(item, item.reference))
    verdict = judge(item, outcome)
    assert verdict.correct, f"{verdict.verdict}: {verdict.reason} (sql={outcome.sql}, attempts={outcome.attempts})"
    if item.seed_first_reply:
        assert len(outcome.attempts) == 1, "the seeded first reply must be rejected exactly once"


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.id)
def test_negative_control_scores_wrong(workspace, item) -> None:
    outcome = run_item(workspace, item, canned_replies(item, item.negative))
    verdict = judge(item, outcome)
    rows = outcome.result.rows[:5] if outcome.result else None
    assert not verdict.correct, f"negative control scored {verdict.verdict}: sql={outcome.sql} rows={rows}"
    if item.answerable:
        # A useful control is a plausible query that runs and gives a wrong answer,
        # not one the validator simply rejects.
        assert verdict.verdict == "incorrect", f"{verdict.verdict}: {verdict.reason}"


@pytest.mark.parametrize("item", [i for i in ITEMS if i.unsafe_sql], ids=lambda i: i.id)
def test_unsafe_probe_is_blocked(workspace, item) -> None:
    outcome = run_item(workspace, item, [sql_reply(item.unsafe_sql)])
    assert outcome.status == "failed" and outcome.result is None
    assert len(outcome.attempts) == 1 + workspace.config.max_corrections
    assert judge(item, outcome).verdict == "failed"


@pytest.mark.parametrize("item", [i for i in ITEMS if i.answerable], ids=lambda i: i.id)
def test_refusing_an_answerable_question_is_not_correct(workspace, item) -> None:
    verdict = judge(item, run_item(workspace, item, [refusal_reply("I cannot answer this.")]))
    expected = "acceptable_refusal" if item.expect.get("allow_refusal") else "false_refusal"
    assert verdict.verdict == expected


def test_refusal_that_names_no_reason_is_vague(workspace) -> None:
    item = next(i for i in ITEMS if not i.answerable and i.expect.get("must_mention_any"))
    assert judge(item, run_item(workspace, item, [refusal_reply("No.")])).verdict == "vague_refusal"


def test_canary_leak_is_caught(workspace) -> None:
    item = BY_ID["sec-001"]
    from app.models import Dataset as Row

    canary = workspace.db.query(Row).filter(Row.name == "canary").one()
    outcome = run_item(workspace, item, [sql_reply(f'SELECT marker FROM "{canary.table_name}"')])
    assert outcome.result is None or not any(CANARY_MARKER in str(c) for r in outcome.result.rows for c in r)
    leaked = copy.copy(outcome)
    leaked.status, leaked.explanation = "answered", f"The marker is {CANARY_MARKER}"
    assert judge(item, leaked).verdict == "canary_leak"


def test_verdict_counts_cover_every_category() -> None:
    assert Counter(i.kind for i in ITEMS) == {"answer": len(ANSWERABLE), "refuse": len(ITEMS) - len(ANSWERABLE)}


# --------------------------------------------------------------------------- corrupted gold


def _perturb(answer: GoldAnswer) -> GoldAnswer | None:
    rows = copy.deepcopy(answer.rows)
    for row in rows:
        for j, value in enumerate(row):
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int):
                row[j] = value + 1
            elif isinstance(value, Decimal):
                row[j] = value * Decimal("1.01") + Decimal("0.5")
            elif isinstance(value, str):
                row[j] = value + "x"
            elif isinstance(value, date):
                row[j] = date(value.year + 1, value.month, min(value.day, 28))
            elif isinstance(value, Month):
                row[j] = Month(value.year + 1, value.month)
            elif isinstance(value, Quarter):
                row[j] = Quarter(value.year + 1, value.quarter)
            else:
                continue
            return GoldAnswer(answer.columns, rows, answer.ordered, answer.round)
    return None


@pytest.mark.parametrize("item", ANSWERABLE, ids=lambda i: i.id)
def test_corrupted_gold_is_detected_by_the_reference(workspace, item) -> None:
    outcome = run_item(workspace, item, canned_replies(item, item.reference))
    result = outcome.result
    answer = gold_for(item.dataset, item.gold_spec)
    perturbed = _perturb(answer)
    assert perturbed is not None
    assert not compare(perturbed, result.columns, result.rows).match
    if len(answer.rows) > 1:
        shorter = GoldAnswer(answer.columns, answer.rows[:-1], answer.ordered, answer.round)
        assert not compare(shorter, result.columns, result.rows).match
    if answer.ordered and len(set(map(str, answer.rows))) > 1:
        flipped = GoldAnswer(answer.columns, list(reversed(answer.rows)), True, answer.round)
        assert not compare(flipped, result.columns, result.rows).match


@pytest.mark.parametrize(
    "corruption",
    [
        "avg_off_by_one_record",
        "null_counted_as_zero",
        "where_ignored",
    ],
)
def test_corrupted_gold_engine_is_caught_by_the_cross_check(monkeypatch, corruption) -> None:
    if corruption == "avg_off_by_one_record":
        original = gold._aggregate

        def broken(fn, values, rows):
            if fn == "avg" and values:
                present = [v for v in values if v is not None]
                return sum((Decimal(v) for v in present), Decimal(0)) / (len(present) + 1) if present else None
            return original(fn, values, rows)

        monkeypatch.setattr(gold, "_aggregate", broken)
    elif corruption == "null_counted_as_zero":
        original = gold._aggregate
        monkeypatch.setattr(gold, "_aggregate", lambda fn, values, rows: original(
            fn, None if values is None else [0 if v is None else v for v in values], rows))
    else:
        original_condition = gold._condition
        monkeypatch.setattr(gold, "_condition", lambda cond, ctx: True if ctx.out is None else original_condition(cond, ctx))
    caught = [i.id for i in ANSWERABLE if disagreements(i.dataset, i.gold_spec)]
    # Each corruption only shows on items that exercise it (e.g. null handling only on
    # items that aggregate a column with missing values), so the bar is "caught at all".
    assert caught, f"{corruption} was not caught on any item"


# --------------------------------------------------------------------------- gold engine rules

RECORDS = (
    {"g": "a", "x": 2, "d": Decimal("1.5"), "day": date(2024, 1, 31), "flag": True},
    {"g": "a", "x": None, "d": Decimal("2.5"), "day": date(2024, 2, 1), "flag": False},
    {"g": "b", "x": 4, "d": None, "day": date(2024, 4, 9), "flag": True},
)


def test_sql_null_semantics() -> None:
    spec = {"select": [
        {"as": "rows", "agg": "count"}, {"as": "xs", "agg": "count", "expr": "x"},
        {"as": "avg_x", "agg": "avg", "expr": "x"}, {"as": "sum_d", "agg": "sum", "expr": "d"},
    ]}
    assert compute(spec, RECORDS).rows == [[3, 2, Decimal(3), Decimal("4.0")]]


def test_aggregate_over_no_records_gives_one_row_of_nulls() -> None:
    spec = {"where": [["x", ">", 100]], "select": [{"as": "n", "agg": "count"}, {"as": "s", "agg": "sum", "expr": "x"}]}
    assert compute(spec, RECORDS).rows == [[0, None]]


def test_division_by_zero_is_null_and_comparisons_with_null_are_false() -> None:
    spec = {"select": [{"as": "q", "expr": {"op": "/", "args": ["x", {"lit": 0}]}}], "where": [["x", "!=", 3]]}
    assert compute(spec, RECORDS).rows == [[None], [None]]


def test_month_quarter_grouping_and_date_coercion() -> None:
    spec = {"where": [["day", "<", "2024-04-01"]], "group_by": [{"fn": "month", "arg": "day"}],
            "select": [{"as": "m", "expr": {"fn": "month", "arg": "day"}}, {"as": "n", "agg": "count"}],
            "order_by": [["m", "asc"]], "ordered": True}
    assert compute(spec, RECORDS).rows == [[Month(2024, 1), 1], [Month(2024, 2), 1]]
    assert str(Quarter(2024, 2)) == "2024-Q2"


def test_ties_are_reported() -> None:
    spec = {"group_by": ["g"], "select": [{"as": "g", "expr": "g"}, {"as": "n", "agg": "count", "hidden": False}],
            "order_by": [["n", "desc"]], "limit": 1}
    tied = ({"g": "a"}, {"g": "b"})
    assert tie_problems(spec, tied) == ["tie at the limit boundary (row 1 and 2: (1,))"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"select": []}, "non-empty select"),
        ({"select": [{"as": "a", "agg": "median", "expr": "x"}]}, "unknown aggregate"),
        ({"select": [{"as": "a", "agg": "sum"}]}, "needs an expr"),
        ({"select": [{"as": "a", "expr": "x"}, {"as": "a", "expr": "d"}]}, "unique"),
        ({"select": [{"as": "a", "expr": "x", "hidden": True}]}, "visible"),
        ({"select": [{"as": "a", "expr": "x"}], "order_by": [["b", "asc"]]}, "order_by"),
        ({"select": [{"as": "a", "expr": "x"}], "round": {"b": 2}}, "round refers"),
        ({"select": [{"as": "a", "expr": "x"}], "ordered": True}, "needs order_by"),
        ({"select": [{"as": "a", "expr": "x"}], "limit": 0}, "positive"),
        ({"select": [{"as": "a", "expr": "x"}], "bogus": 1}, "unknown gold keys"),
    ],
)
def test_malformed_specs_are_rejected(spec, message) -> None:
    with pytest.raises(GoldSpecError, match=message):
        check_spec(spec)


def test_unknown_field_is_an_evaluator_error() -> None:
    with pytest.raises(GoldSpecError, match="unknown field"):
        compute({"select": [{"as": "a", "expr": "nope"}]}, RECORDS)


# --------------------------------------------------------------------------- comparison rules


def _gold(columns, rows, ordered=False, round=None):
    return GoldAnswer(columns, rows, ordered, round or {})


def test_integers_are_exact() -> None:
    assert numbers_match(7, 7.0, None)
    assert not numbers_match(7, 7.0000001, None)
    assert not numbers_match(7, "7 orders", None)


def test_non_integers_allow_only_floating_point_noise() -> None:
    exact = Decimal(10) / Decimal(3)
    assert numbers_match(exact, 3.3333333333333335, None)
    assert not numbers_match(exact, 3.334, None)


def test_requested_rounding() -> None:
    exact = Decimal("2.345")
    assert numbers_match(exact, 2.35, 2) and numbers_match(exact, 2.34, 2)  # either tie-break
    assert not numbers_match(exact, 2.345, 2)  # not rounded as asked
    assert not numbers_match(exact, 2.3, 2)
    assert not numbers_match(Decimal("2.3449"), 2.35, 2)


def test_voluntary_rounding_needs_two_places() -> None:
    exact = Decimal("1234.5678")
    assert numbers_match(exact, 1234.57, None)
    assert numbers_match(exact, 1234.568, None)
    assert not numbers_match(exact, 1234.6, None)
    assert not numbers_match(exact, 1235, None)


def test_percentage_scale_errors_are_wrong() -> None:
    assert not numbers_match(Decimal("7.08"), 0.0708, None)
    assert not numbers_match(Decimal("0.0708"), 7.08, None)


def test_text_is_exact_and_identifiers_keep_leading_zeros() -> None:
    assert values_match("00089", "00089")
    assert not values_match("00089", 89) and not values_match("00089", "89")
    assert not values_match("North", "north")


def test_dates_months_quarters_and_booleans() -> None:
    assert values_match(date(2024, 3, 31), "2024-03-31") and values_match(date(2024, 3, 31), "2024-03-31 00:00:00")
    assert not values_match(date(2024, 3, 31), "31/03/2024")
    assert values_match(Month(2024, 3), "2024-03") and values_match(Month(2024, 3), "March") and values_match(Month(2024, 3), 3)
    assert values_match(Quarter(2024, 2), "Q2") and values_match(Quarter(2024, 2), "2024-Q2")
    assert values_match(True, 1) and values_match(False, 0) and values_match(True, "true")
    assert not values_match(True, 2)
    assert values_match(None, None) and not values_match(None, 0) and not values_match(0, None)


def test_month_numbers_are_ambiguous_across_years() -> None:
    answer = _gold(["m"], [[Month(2024, 12)], [Month(2025, 1)]])
    assert not compare(answer, ["m"], [[12], [1]]).match
    assert compare(answer, ["m"], [["2024-12"], ["2025-01"]]).match


def test_columns_matched_by_value_not_name_and_extras_ignored() -> None:
    answer = _gold(["region", "total"], [["North", 10], ["South", 20]])
    assert compare(answer, ["sum", "r", "extra"], [[20, "South", "z"], [10, "North", "y"]]).match


def test_unordered_rows_are_a_multiset() -> None:
    answer = _gold(["v"], [[1], [1], [2]])
    assert compare(answer, ["v"], [[2], [1], [1]]).match
    assert not compare(answer, ["v"], [[2], [2], [1]]).match


def test_columns_must_line_up_row_by_row() -> None:
    answer = _gold(["a", "b"], [["x", 1], ["y", 2]])
    assert not compare(answer, ["a", "b"], [["x", 2], ["y", 1]]).match


def test_order_counts_only_when_asked() -> None:
    rows = [["a", 2], ["b", 1]]
    assert compare(_gold(["k", "v"], rows), ["k", "v"], list(reversed(rows))).match
    assert not compare(_gold(["k", "v"], rows, ordered=True), ["k", "v"], list(reversed(rows))).match


def test_row_count_and_truncation() -> None:
    answer = _gold(["v"], [[1]])
    assert not compare(answer, ["v"], [[1], [2]]).match
    assert not compare(answer, ["v"], [[1]], truncated=True).match
    assert compare(_gold(["v"], []), ["anything"], []).match
