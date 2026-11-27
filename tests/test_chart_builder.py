import pytest

from app.services.chart_builder import (
    MAX_BAR_POINTS,
    ChartSpec,
    ChartSuggestion,
    build_chart,
    load_chart_spec,
    parse_suggestion,
)

PRODUCTS = (["product", "revenue", "units"], [["Widget", 150.5, 10], ["Gadget", 99, 4], ["Gizmo", 40, 7]])
MONTHS = (["month", "revenue"], [["2024-03", 30], ["2024-01", 10], ["2024-02", 20]])


def suggest(type_: str, label: str = "", values: list[str] | None = None, title: str = "") -> ChartSuggestion:
    return ChartSuggestion(type=type_, label_column=label, value_columns=values or [], title=title)


# ------------------------------------------------------------------ valid suggestions


def test_bar_from_suggestion() -> None:
    spec = build_chart(*PRODUCTS, suggest("bar", "product", ["revenue"], "Revenue by product"))
    assert spec is not None
    assert spec.type == "bar" and spec.source == "ai"
    assert spec.title == "Revenue by product"
    assert spec.labels == ["Widget", "Gadget", "Gizmo"]
    assert spec.datasets[0].label == "Revenue"
    assert spec.datasets[0].data == [150.5, 99.0, 40.0]
    assert (spec.x_title, spec.y_title) == ("Product", "Revenue")


def test_multi_series_bar_has_no_single_y_title() -> None:
    spec = build_chart(*PRODUCTS, suggest("bar", "product", ["revenue", "units"]))
    assert [d.label for d in spec.datasets] == ["Revenue", "Units"]
    assert spec.y_title == ""
    assert spec.title == "Revenue and Units by Product"


def test_line_sorts_points_by_period() -> None:
    spec = build_chart(*MONTHS, suggest("line", "month", ["revenue"]))
    assert spec.type == "line"
    assert spec.labels == ["2024-01", "2024-02", "2024-03"]
    assert spec.datasets[0].data == [10.0, 20.0, 30.0]


def test_line_accepts_numeric_labels() -> None:
    spec = build_chart(["year", "n"], [[2023, 5], [2021, 1], [2022, 3]], suggest("line", "year", ["n"]))
    assert spec.labels == ["2021", "2022", "2023"]


def test_pie_with_valid_parts() -> None:
    spec = build_chart(*PRODUCTS, suggest("pie", "product", ["units"]))
    assert spec.type == "pie" and spec.y_title == ""


def test_missing_values_become_gaps_and_labels() -> None:
    spec = build_chart(["region", "sales"], [["North", 5], [None, 3], ["South", None]], suggest("bar", "region", ["sales"]))
    assert spec.labels == ["North", "(missing)", "South"]
    assert spec.datasets[0].data == [5.0, 3.0, None]


def test_long_labels_and_titles_are_trimmed() -> None:
    spec = build_chart(["name", "v"], [["x" * 100, 1], ["y", 2]], suggest("bar", "name", ["v"], "t" * 300))
    assert len(spec.labels[0]) == 40 and spec.labels[0].endswith("…")
    assert len(spec.title) == 120


# ------------------------------------------------------------------ rejected suggestions fall back


@pytest.mark.parametrize(
    "suggestion",
    [
        suggest("bar", "nope", ["revenue"]),  # unknown label column
        suggest("bar", "product", ["nope"]),  # unknown value column
        suggest("bar", "product", []),  # no values
        suggest("bar", "product", ["product"]),  # label reused as value
        suggest("bar", "revenue", ["product"]),  # text column as values
        suggest("line", "product", ["revenue"]),  # line over unordered text labels
        suggest("bar", "product", ["revenue", "revenue"]),  # duplicate series
    ],
)
def test_unusable_suggestion_falls_back_to_auto_bar(suggestion: ChartSuggestion) -> None:
    spec = build_chart(*PRODUCTS, suggestion)
    assert spec is not None
    assert spec.source == "auto" and spec.type == "bar"
    assert spec.labels == ["Widget", "Gadget", "Gizmo"]
    assert [d.label for d in spec.datasets] == ["Revenue", "Units"]


def test_too_many_series_rejected() -> None:
    columns = ["k", "a", "b", "c", "d"]
    rows = [["x", 1, 2, 3, 4], ["y", 5, 6, 7, 8]]
    spec = build_chart(columns, rows, suggest("bar", "k", ["a", "b", "c", "d"]))
    assert spec.source == "auto"
    assert len(spec.datasets) == 3  # heuristic caps series too


@pytest.mark.parametrize(
    ("rows", "why"),
    [
        ([["a", 1], ["b", 2]], "two slices"),
        ([["a", 1], ["b", 2], ["c", 3], ["d", 4], ["e", 5], ["f", 6], ["g", 7]], "seven slices"),
        ([["a", 5], ["b", -1], ["c", 3]], "negative slice"),
        ([["a", 0], ["b", 0], ["c", 0]], "zero total"),
        ([["a", 5], ["b", None], ["c", 3]], "missing slice"),
    ],
)
def test_pie_rules(rows: list[list], why: str) -> None:
    spec = build_chart(["k", "v"], rows, suggest("pie", "k", ["v"]))
    assert spec is None or spec.type != "pie", why


def test_pie_needs_single_value_column() -> None:
    spec = build_chart(*PRODUCTS, suggest("pie", "product", ["revenue", "units"]))
    assert spec.type == "bar" and spec.source == "auto"


def test_bar_point_limit() -> None:
    rows = [[f"item {i}", i] for i in range(MAX_BAR_POINTS + 1)]
    assert build_chart(["name", "v"], rows, suggest("bar", "name", ["v"])) is None


def test_ai_none_is_respected() -> None:
    assert build_chart(*PRODUCTS, suggest("none")) is None


# ------------------------------------------------------------------ heuristic


def test_auto_line_for_periods() -> None:
    spec = build_chart(*MONTHS, None)
    assert spec.type == "line" and spec.source == "auto"


def test_auto_never_picks_pie() -> None:
    spec = build_chart(["k", "v"], [["a", 1], ["b", 2], ["c", 3]], None)
    assert spec.type == "bar"


@pytest.mark.parametrize(
    ("columns", "rows"),
    [
        (["total"], [[42]]),  # single number: a headline, not a chart
        (["product", "revenue"], [["Widget", 10]]),  # one-bar chart
        (["a", "b"], [[1, 2], [3, 4]]),  # no category column
        (["name", "city"], [["x", "y"], ["z", "w"]]),  # no numeric column
        (["product", "revenue"], []),  # empty result
        ([], []),
    ],
)
def test_auto_declines_unchartable_results(columns: list[str], rows: list[list]) -> None:
    assert build_chart(columns, rows, None) is None


def test_booleans_are_not_numbers() -> None:
    assert build_chart(["k", "flag"], [["a", True], ["b", False]], None) is None


# ------------------------------------------------------------------ parsing & stored specs


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "bar",
        [],
        {"type": "scatter", "label_column": "a", "value_columns": ["b"]},
        {"type": "bar", "label_column": "a", "value_columns": "b"},
        {"type": "bar", "value_columns": ["x"] * 20},
        {"label_column": "a"},
    ],
)
def test_parse_suggestion_ignores_malformed(raw: object) -> None:
    assert parse_suggestion(raw) is None


def test_parse_suggestion_cleans_values() -> None:
    s = parse_suggestion({"type": "bar", "label_column": " product ", "value_columns": [" revenue ", ""], "title": " T "})
    assert s == ChartSuggestion(type="bar", label_column="product", value_columns=["revenue"], title="T")


def test_stored_spec_round_trip_and_rejection() -> None:
    spec = build_chart(*PRODUCTS, suggest("bar", "product", ["revenue"]))
    assert load_chart_spec(spec.model_dump()) == spec
    assert load_chart_spec(None) is None
    assert load_chart_spec({"type": "bar"}) is None
    tampered = spec.model_dump() | {"type": "doughnut"}
    assert load_chart_spec(tampered) is None


def test_summary_text() -> None:
    spec = build_chart(*PRODUCTS, suggest("bar", "product", ["revenue"]))
    assert spec.summary() == "Bar chart of Revenue by Product, 3 bars. Exact values are in the table."


def test_spec_never_contains_code_fields() -> None:
    spec = build_chart(*PRODUCTS, suggest("bar", "product", ["revenue"]))
    assert set(spec.model_dump()) == set(ChartSpec.model_fields)
