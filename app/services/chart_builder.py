"""Turn query results into a controlled chart specification.

The AI may *suggest* a chart (type + which result columns to use), but it never
produces chart code. This module validates any suggestion against the actual
result columns and values, falls back to a conservative heuristic when the
suggestion is unusable, and emits a small, fixed-shape spec that the frontend
renders with Chart.js. Every number in the spec comes from the query result.

Rules (deliberately strict):

* bar  - one label column, 1-3 numeric value columns, 2..MAX_BAR_POINTS rows;
* line - labels must be ordered values (dates/periods or numbers); points are
  sorted by label; 2..MAX_LINE_POINTS rows;
* pie  - only when explicitly suggested: one value column, MIN_PIE_SLICES..
  MAX_PIE_SLICES rows, all values present and non-negative, total > 0.
  The heuristic never picks a pie (comparisons read better as bars).
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

ChartType = Literal["bar", "line", "pie"]

MAX_SERIES = 3
MAX_BAR_POINTS = 50
MAX_LINE_POINTS = 500
MIN_PIE_SLICES = 3
MAX_PIE_SLICES = 6
MAX_LABEL_LENGTH = 40
MAX_TITLE_LENGTH = 120
MISSING_LABEL = "(missing)"

# ISO dates/datetimes, year-month, year, and year-quarter / year-week labels.
_PERIOD_RE = re.compile(
    r"^\d{4}(-(0[1-9]|1[0-2])(-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?)?)?$"
    r"|^\d{4}-(Q[1-4]|W\d{2})$"
)


class ChartSuggestion(BaseModel):
    """What the AI may propose. Column names are checked against the result later."""

    type: Literal["bar", "line", "pie", "none"]
    label_column: str = Field(default="", max_length=200)
    value_columns: list[str] = Field(default_factory=list, max_length=10)
    title: str = Field(default="", max_length=500)

    @field_validator("label_column", "title")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @field_validator("value_columns")
    @classmethod
    def _strip_all(cls, value: list[str]) -> list[str]:
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]


class ChartDataset(BaseModel):
    label: str
    data: list[float | None]


class ChartSpec(BaseModel):
    """The only chart description the frontend accepts."""

    version: Literal[1] = 1
    type: ChartType
    title: str = Field(max_length=MAX_TITLE_LENGTH)
    labels: list[str]
    datasets: list[ChartDataset] = Field(min_length=1, max_length=MAX_SERIES)
    x_title: str = ""
    y_title: str = ""
    source: Literal["ai", "auto"]

    def summary(self) -> str:
        """A one-sentence text alternative for screen readers."""
        kind, unit = {"bar": ("Bar chart", "bars"), "line": ("Line chart", "points"), "pie": ("Pie chart", "slices")}[self.type]
        series = " and ".join(d.label for d in self.datasets)
        count = len(self.labels) * (len(self.datasets) if self.type == "bar" else 1)
        return f"{kind} of {series} by {self.x_title}, {count} {unit}. Exact values are in the table."


class ChartRejected(ValueError):
    """A suggestion cannot be drawn from these results (reason is for logs/tests)."""


def parse_suggestion(raw: Any) -> ChartSuggestion | None:
    """Leniently read the AI's chart field; anything malformed is ignored, never fatal."""
    if not isinstance(raw, dict):
        return None
    try:
        return ChartSuggestion.model_validate(raw)
    except ValidationError:
        return None


# --------------------------------------------------------------------------- helpers


def humanize(name: str) -> str:
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else name


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _label(value: Any) -> str:
    if value is None:
        return MISSING_LABEL
    text = str(value)
    return text if len(text) <= MAX_LABEL_LENGTH else text[: MAX_LABEL_LENGTH - 1] + "…"


def _column_kind(values: list[Any]) -> str:
    """numeric | period | text | empty, judged from the non-null values."""
    present = [v for v in values if v is not None]
    if not present:
        return "empty"
    if all(_is_number(v) for v in present):
        return "numeric"
    if all(isinstance(v, str) and _PERIOD_RE.match(v) for v in present):
        return "period"
    return "text"


def _sort_key(value: Any) -> tuple[int, Any]:
    # None sorts last; numbers numerically; period strings lexically (ISO order).
    if value is None:
        return (1, 0)
    return (0, value)


# --------------------------------------------------------------------------- building


def _build(
    chart_type: ChartType,
    columns: list[str],
    rows: list[list[Any]],
    label_column: str,
    value_columns: list[str],
    title: str,
    source: Literal["ai", "auto"],
) -> ChartSpec:
    if label_column not in columns:
        raise ChartRejected(f"unknown label column {label_column!r}")
    if not value_columns:
        raise ChartRejected("no value columns")
    if len(value_columns) > MAX_SERIES:
        raise ChartRejected(f"more than {MAX_SERIES} value columns")
    if len(set(value_columns)) != len(value_columns) or label_column in value_columns:
        raise ChartRejected("value columns must be distinct and differ from the label column")
    for name in value_columns:
        if name not in columns:
            raise ChartRejected(f"unknown value column {name!r}")

    label_idx = columns.index(label_column)
    value_idx = [columns.index(v) for v in value_columns]

    for i in value_idx:
        values = [row[i] for row in rows]
        if any(v is not None and not _is_number(v) for v in values):
            raise ChartRejected(f"column {columns[i]!r} is not numeric")
        if all(v is None for v in values):
            raise ChartRejected(f"column {columns[i]!r} has no values")

    n = len(rows)
    if chart_type == "bar":
        if not 2 <= n <= MAX_BAR_POINTS:
            raise ChartRejected(f"bar charts need 2-{MAX_BAR_POINTS} rows, got {n}")
    elif chart_type == "line":
        if not 2 <= n <= MAX_LINE_POINTS:
            raise ChartRejected(f"line charts need 2-{MAX_LINE_POINTS} rows, got {n}")
        if _column_kind([row[label_idx] for row in rows]) not in ("period", "numeric"):
            raise ChartRejected("line charts need dates, periods or numbers as labels")
        rows = sorted(rows, key=lambda r: _sort_key(r[label_idx]))
    elif chart_type == "pie":
        if len(value_idx) != 1:
            raise ChartRejected("pie charts take exactly one value column")
        if not MIN_PIE_SLICES <= n <= MAX_PIE_SLICES:
            raise ChartRejected(f"pie charts need {MIN_PIE_SLICES}-{MAX_PIE_SLICES} slices, got {n}")
        slices = [row[value_idx[0]] for row in rows]
        if any(v is None or v < 0 for v in slices) or sum(slices) <= 0:
            raise ChartRejected("pie slices must be present, non-negative and sum to more than zero")

    title = (title or f"{' and '.join(humanize(v) for v in value_columns)} by {humanize(label_column)}")
    return ChartSpec(
        type=chart_type,
        title=title[:MAX_TITLE_LENGTH],
        labels=[_label(row[label_idx]) for row in rows],
        datasets=[
            ChartDataset(label=humanize(columns[i]), data=[float(row[i]) if row[i] is not None else None for row in rows])
            for i in value_idx
        ],
        x_title=humanize(label_column),
        y_title=humanize(columns[value_idx[0]]) if len(value_idx) == 1 and chart_type != "pie" else "",
        source=source,
    )


def _auto_chart(columns: list[str], rows: list[list[Any]]) -> ChartSpec | None:
    """Conservative fallback: first text/period column as labels, numeric columns as values."""
    if len(rows) < 2:
        return None
    kinds = [_column_kind([row[i] for row in rows]) for i in range(len(columns))]
    label_idx = next((i for i, k in enumerate(kinds) if k in ("text", "period")), None)
    if label_idx is None:
        return None  # e.g. only numbers: no reliable category axis
    value_cols = [columns[i] for i, k in enumerate(kinds) if k == "numeric" and i != label_idx][:MAX_SERIES]
    if not value_cols:
        return None
    chart_type: ChartType = "line" if kinds[label_idx] == "period" else "bar"
    try:
        return _build(chart_type, columns, rows, columns[label_idx], value_cols, "", "auto")
    except ChartRejected:
        return None


def build_chart(columns: list[str], rows: list[list[Any]], suggestion: ChartSuggestion | None) -> ChartSpec | None:
    """Return a validated chart spec for these results, or None when no chart fits.

    An explicit "none" from the AI is respected (e.g. a single headline number).
    An unusable suggestion falls back to the heuristic rather than failing.
    """
    if not columns or not rows:
        return None
    if suggestion is not None:
        if suggestion.type == "none":
            return None
        try:
            return _build(
                suggestion.type,
                columns,
                rows,
                suggestion.label_column,
                suggestion.value_columns,
                suggestion.title,
                "ai",
            )
        except ChartRejected:
            pass
    return _auto_chart(columns, rows)


def load_chart_spec(raw: Any) -> ChartSpec | None:
    """Re-validate a stored spec before rendering (old or tampered rows render no chart)."""
    if not isinstance(raw, dict):
        return None
    try:
        return ChartSpec.model_validate(raw)
    except ValidationError:
        return None
