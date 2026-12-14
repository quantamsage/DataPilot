"""Deterministic dataset profiling with Pandas (no AI involved)."""

import math

import pandas as pd

from app.schemas import (
    BooleanStats,
    ColumnInfo,
    ColumnProfile,
    DatasetProfile,
    DatetimeStats,
    NumericStats,
    ValueCount,
)
from app.services.data_quality import detect_issues

# Bump when the profile format or quality rules change: stored profiles with an
# older version are recomputed on next view.
# 2: column units and interpretation; findings for flagged columns.
# 3: non-finite numeric values excluded from statistics and explicitly flagged.
PROFILE_VERSION = 3
TOP_VALUES_LIMIT = 5
MAX_VALUE_LENGTH = 100


def clean_number(value: object) -> float | None:
    """Convert NumPy/pandas numbers to plain floats; NaN and infinity become None (JSON-safe)."""
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return round(number, 6) if math.isfinite(number) else None


def truncate(value: object) -> str:
    text = str(value)
    return text if len(text) <= MAX_VALUE_LENGTH else text[: MAX_VALUE_LENGTH - 1] + "…"


def numeric_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return values[~values.isin([float("inf"), float("-inf")])]


def _numeric_stats(series: pd.Series) -> NumericStats | None:
    values = numeric_values(series)
    if values.empty:
        return None
    return NumericStats(
        mean=clean_number(values.mean()),
        std=clean_number(values.std()) if len(values) > 1 else None,
        min=clean_number(values.min()),
        q1=clean_number(values.quantile(0.25)),
        median=clean_number(values.median()),
        q3=clean_number(values.quantile(0.75)),
        max=clean_number(values.max()),
    )


def _datetime_stats(present: pd.Series) -> DatetimeStats | None:
    if present.empty:
        return None
    parsed = pd.to_datetime(present, errors="coerce", format="mixed")
    valid = present[parsed.notna()]
    if valid.empty:
        return None
    ordered = parsed[parsed.notna()]
    return DatetimeStats(min=str(valid[ordered.idxmin()]), max=str(valid[ordered.idxmax()]))


def _boolean_stats(present: pd.Series) -> BooleanStats:
    values = numeric_values(present)
    return BooleanStats(true_count=int((values == 1).sum()), false_count=int((values == 0).sum()))


def _top_values(present: pd.Series) -> list[ValueCount]:
    counts = present.astype(str).value_counts().head(TOP_VALUES_LIMIT)
    return [ValueCount(value=truncate(value), count=int(count)) for value, count in counts.items()]


def profile_column(series: pd.Series, column: ColumnInfo, row_count: int) -> ColumnProfile:
    present = series.dropna()
    missing = row_count - len(present)
    profile = ColumnProfile(
        column_name=column.column_name,
        original_name=column.original_name,
        detected_type=column.detected_type,
        unit=column.unit,
        interpretation=column.interpretation,
        non_null_count=len(present),
        missing_count=missing,
        missing_pct=round(100 * missing / row_count, 2) if row_count else 0.0,
        unique_count=int(present.nunique()),
    )
    if column.detected_type in ("integer", "float"):
        profile.numeric = _numeric_stats(present)
    elif column.detected_type == "datetime":
        profile.dates = _datetime_stats(present)
    elif column.detected_type == "boolean":
        profile.boolean = _boolean_stats(present)
    elif column.detected_type == "text":
        profile.top_values = _top_values(present)
    return profile


def build_profile(frame: pd.DataFrame, columns: list[ColumnInfo]) -> DatasetProfile:
    """Profile a dataset table loaded with ``dataset_storage.read_table``."""
    row_count = len(frame)
    column_profiles = [profile_column(frame[c.column_name], c, row_count) for c in columns]
    # Companion "<column>_original" columns repeat uploaded text; they are profiled (so
    # the page can show them) but not counted as data or checked a second time.
    data_columns = [c.column_name for c in columns if not c.is_original]
    data_frame = frame[data_columns]
    duplicate_mask = data_frame.duplicated(keep="first") if row_count else pd.Series(dtype=bool)
    duplicate_rows = [int(i) + 1 for i in data_frame.index[duplicate_mask]]
    data_profiles = [p for p in column_profiles if not p.is_original]

    return DatasetProfile(
        version=PROFILE_VERSION,
        row_count=row_count,
        column_count=len(data_columns),
        total_cells=row_count * len(data_columns),
        missing_cells=sum(c.missing_count for c in data_profiles),
        duplicate_row_count=len(duplicate_rows),
        columns=column_profiles,
        issues=detect_issues(data_frame, data_profiles, duplicate_rows),
    )
