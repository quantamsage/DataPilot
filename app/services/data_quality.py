"""Deterministic data-quality checks.

Every check looks at the stored data and the column profiles and returns
``QualityIssue`` objects with the evidence (``stats``) behind the finding.
Nothing here modifies the dataset.
"""

import re

import pandas as pd

from app.schemas import ColumnProfile, QualityIssue
from app.services.file_parser import DATE_PATTERN

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
MAX_EXAMPLES = 5

# Thresholds (percent of rows) for missing-value severity.
MISSING_HIGH_PCT = 50.0
MISSING_MEDIUM_PCT = 5.0
# Fraction of non-null text values that must look numeric / like dates before
# the column is reported as having inconsistent types.
INCONSISTENT_TYPE_RATIO = 0.5
IQR_MULTIPLIER = 1.5
MIN_VALUES_FOR_OUTLIERS = 8
MIN_ROWS_FOR_IDENTIFIER = 10
HIGH_CARDINALITY_RATIO = 0.9
MIN_ROWS_FOR_HIGH_CARDINALITY = 20

_FORMATTING_CHARS_RE = re.compile(r"[,\s$€£¥%]")


def _pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def _examples(values: pd.Series) -> list[str]:
    return [str(v)[:100] for v in pd.unique(values)[:MAX_EXAMPLES]]


# --------------------------------------------------------------------------- dataset-level checks


def check_duplicates(row_count: int, duplicate_rows: list[int]) -> list[QualityIssue]:
    if not duplicate_rows:
        return []
    pct = _pct(len(duplicate_rows), row_count)
    return [
        QualityIssue(
            issue_type="duplicate_rows",
            severity="high" if pct >= 10 else "medium",
            title="Duplicate records",
            columns=[],
            explanation=(
                f"{len(duplicate_rows):,} row(s) ({pct}%) are exact copies of an earlier row. "
                "Duplicates inflate counts, sums and averages."
            ),
            recommendation=(
                "Check whether the duplicates are genuine repeated events or accidental copies "
                "(e.g. a file exported twice). Remove accidental copies at the source before analysis."
            ),
            stats={"duplicate_rows": len(duplicate_rows), "duplicate_pct": pct, "example_rows": duplicate_rows[:MAX_EXAMPLES]},
        )
    ]


# --------------------------------------------------------------------------- column checks


# Findings for columns the upload could not read with confidence (interpretation.py, legacy.py).
_INTERPRETATION_ISSUES: dict[str, tuple[str, str, str]] = {
    # issue: (severity, title, recommendation)
    "ambiguous_number_format": (
        "medium",
        "Number format could not be confirmed in “{name}”",
        "Re-upload the file and choose its number format (decimal point or decimal comma).",
    ),
    "contradictory_number_format": (
        "medium",
        "Conflicting number formats in “{name}”",
        "Make every value in the column use the same decimal separator, then re-upload.",
    ),
    "mixed_units": (
        "medium",
        "Different units or currencies in “{name}”",
        "Split the values into one column per unit or currency (or convert them first), then re-upload.",
    ),
    "too_precise": (
        "medium",
        "Values in “{name}” are too precise to store as numbers",
        "Keep the column as text, or round the values deliberately at the source if that precision is not needed.",
    ),
    "mixed_numbers_and_text": (
        "medium",
        "Mixed numbers and text in “{name}”",
        "Replace placeholders (e.g. “unknown”, “-”) with empty cells, then re-upload.",
    ),
    "unrecognised_number_format": (
        "medium",
        "Numbers in an unsupported format in “{name}”",
        "Export the numbers as plain digits (units in the column header), then re-upload.",
    ),
    "ambiguous_dates": (
        "medium",
        "Date order could not be confirmed in “{name}”",
        "Re-upload the file and choose its date order (day first or month first), or use YYYY-MM-DD dates.",
    ),
    "contradictory_dates": (
        "medium",
        "Conflicting date orders in “{name}”",
        "Make every date use the same order (preferably YYYY-MM-DD), then re-upload.",
    ),
    "invalid_dates": (
        "medium",
        "Invalid dates in “{name}”",
        "Correct the dates listed below (for example 31 February, or 29 February in a non-leap year), then re-upload.",
    ),
    "two_digit_year": (
        "medium",
        "Two-digit years in “{name}”",
        "Write years with four digits, then re-upload.",
    ),
    "mixed_date_formats": (
        "medium",
        "Mixed date formats in “{name}”",
        "Write every date the same way (preferably YYYY-MM-DD), then re-upload.",
    ),
    "legacy_text_numbers": (
        "high",
        "Calculations blocked on “{name}”: re-upload needed",
        "Re-upload the file so the column can be read as numbers. Earlier answers that used this column may be wrong.",
    ),
    "legacy_dates": (
        "low",
        "Date order of “{name}” was not checked",
        "Re-upload the file if its dates were not written year-month-day.",
    ),
}


def check_interpretation(profile: ColumnProfile) -> list[QualityIssue]:
    """Report how a column could not be read with confidence, from the record made at upload."""
    info = profile.interpretation or {}
    issue = info.get("issue")
    if not isinstance(issue, str) or issue not in _INTERPRETATION_ISSUES:
        return []
    severity, title, recommendation = _INTERPRETATION_ISSUES[issue]
    stats: dict[str, object] = {}
    if info.get("examples"):
        stats["examples"] = list(info["examples"])[:MAX_EXAMPLES]
    if info.get("restriction") == "strict":
        stats["calculations"] = "blocked until re-uploaded"
    return [
        QualityIssue(
            issue_type=issue,
            severity=severity,  # type: ignore[arg-type]
            title=title.format(name=profile.column_name),
            columns=[profile.column_name],
            explanation=str(info.get("reason") or ""),
            recommendation=recommendation,
            stats=stats,
        )
    ]


def _interpretation_decided(profile: ColumnProfile) -> bool:
    """True when the upload already decided how to read this text column (so the older heuristic is skipped)."""
    info = profile.interpretation or {}
    return bool(info.get("issue")) or info.get("status") in ("identifier", "original")


def check_missing(profile: ColumnProfile, row_count: int) -> list[QualityIssue]:
    name = profile.column_name
    if profile.missing_count == 0:
        return []
    if profile.non_null_count == 0:
        return [
            QualityIssue(
                issue_type="empty_column",
                severity="high",
                title=f"Column “{name}” is empty",
                columns=[name],
                explanation="Every value in this column is missing.",
                recommendation="Check the source export; if the column is not needed, ignore it in analysis.",
                stats={"missing": profile.missing_count, "missing_pct": 100.0},
            )
        ]
    pct = profile.missing_pct
    severity = "high" if pct >= MISSING_HIGH_PCT else "medium" if pct >= MISSING_MEDIUM_PCT else "low"
    return [
        QualityIssue(
            issue_type="missing_values",
            severity=severity,
            title=f"Missing values in “{name}”",
            columns=[name],
            explanation=f"{profile.missing_count:,} of {row_count:,} rows ({pct}%) have no value in this column.",
            recommendation=(
                "Results that use this column will only reflect rows with a value. "
                + (
                    "With this many gaps, treat conclusions based on it with caution or find a more complete source."
                    if severity == "high"
                    else "Decide whether missing values should be excluded, filled with a default, or investigated."
                )
            ),
            stats={"missing": profile.missing_count, "missing_pct": pct},
        )
    ]


def check_non_finite(series: pd.Series, profile: ColumnProfile) -> list[QualityIssue]:
    if profile.detected_type not in ("integer", "float"):
        return []
    values = pd.to_numeric(series, errors="coerce")
    count = int(values.isin([float("inf"), float("-inf")]).sum())
    if not count:
        return []
    return [QualityIssue(
        issue_type="non_finite_values",
        severity="high",
        title=f"Infinite values in “{profile.column_name}”",
        columns=[profile.column_name],
        explanation=f"{count} infinite value(s) are excluded from profiling statistics, but remain in the stored data.",
        recommendation="Correct these values at the source before relying on numerical analysis.",
        stats={"non_finite_count": count},
    )]


def check_outliers(series: pd.Series, profile: ColumnProfile) -> list[QualityIssue]:
    if profile.detected_type not in ("integer", "float"):
        return []
    values = pd.to_numeric(series, errors="coerce").dropna()
    values = values[~values.isin([float("inf"), float("-inf")])]
    if len(values) < MIN_VALUES_FOR_OUTLIERS:
        return []
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:  # most values identical; IQR rule would flag every other value
        return []
    lower, upper = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
    outliers = values[(values < lower) | (values > upper)]
    if outliers.empty:
        return []
    pct = _pct(len(outliers), len(values))
    extremes = outliers.reindex((outliers - values.median()).abs().sort_values(ascending=False).index)
    name = profile.column_name
    return [
        QualityIssue(
            issue_type="outliers",
            severity="medium" if pct > 5 else "low",
            title=f"Potential outliers in “{name}”",
            columns=[name],
            explanation=(
                f"{len(outliers):,} value(s) ({pct}% of finite numeric values) fall outside the typical range "
                f"{round(lower, 4)} to {round(upper, 4)} (1.5 × interquartile range)."
            ),
            recommendation=(
                "Verify these values against the source. Genuine extremes can be kept, but data-entry errors "
                "(extra digits, wrong units) will distort averages and totals."
            ),
            stats={
                "outlier_count": len(outliers),
                "outlier_pct": pct,
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4),
                "examples": [round(float(v), 4) for v in pd.unique(extremes)[:MAX_EXAMPLES]],
            },
        )
    ]


def check_constant(profile: ColumnProfile) -> list[QualityIssue]:
    if profile.unique_count != 1 or profile.non_null_count < 2:
        return []
    name = profile.column_name
    return [
        QualityIssue(
            issue_type="constant_column",
            severity="low",
            title=f"Column “{name}” has a single value",
            columns=[name],
            explanation="All non-missing values in this column are identical, so it carries no information for comparisons.",
            recommendation="It can usually be ignored in analysis.",
            stats={"non_null": profile.non_null_count},
        )
    ]


def check_inconsistent_types(series: pd.Series, profile: ColumnProfile) -> list[QualityIssue]:
    """Text columns whose values are mostly numbers or dates, i.e. a few entries break the type."""
    if profile.detected_type != "text":
        return []
    present = series.dropna().astype(str).str.strip()
    present = present[present != ""]
    if present.empty:
        return []
    name = profile.column_name

    numeric = pd.to_numeric(present, errors="coerce").notna()
    formatted = pd.to_numeric(present.str.replace(_FORMATTING_CHARS_RE, "", regex=True), errors="coerce").notna()
    numeric_ratio, formatted_ratio = float(numeric.mean()), float(formatted.mean())

    if formatted_ratio >= INCONSISTENT_TYPE_RATIO and formatted_ratio > numeric_ratio:
        bad = present[formatted & ~numeric]
        return [
            QualityIssue(
                issue_type="formatted_numbers",
                severity="medium",
                title=f"Numbers stored as formatted text in “{name}”",
                columns=[name],
                explanation=(
                    f"{len(bad):,} value(s) look like numbers but contain formatting such as thousands separators, "
                    "currency symbols or percent signs, so the column was stored as text and cannot be summed or averaged."
                ),
                recommendation="Export the numbers without formatting (plain digits and a decimal point) and re-upload.",
                stats={"formatted_values": len(bad), "examples": _examples(bad)},
            )
        ]

    if INCONSISTENT_TYPE_RATIO <= numeric_ratio < 1:
        bad = present[~numeric]
        return [
            QualityIssue(
                issue_type="inconsistent_type",
                severity="medium",
                title=f"Mixed numbers and text in “{name}”",
                columns=[name],
                explanation=(
                    f"{round(numeric_ratio * 100, 1)}% of values are numeric but {len(bad):,} are not, "
                    "so the whole column is treated as text."
                ),
                recommendation=(
                    "Check the non-numeric entries listed below. Replace placeholders (e.g. “unknown”, “-”) "
                    "with empty cells so the column can be analysed as numbers."
                ),
                stats={"numeric_pct": round(numeric_ratio * 100, 1), "non_numeric_values": len(bad), "examples": _examples(bad)},
            )
        ]

    date_like = present.str.match(DATE_PATTERN)
    valid_date = date_like & pd.to_datetime(present.where(date_like), errors="coerce", format="mixed").notna()
    date_ratio = float(date_like.mean())
    if date_ratio >= INCONSISTENT_TYPE_RATIO and not valid_date.all():
        bad = present[~valid_date]
        return [
            QualityIssue(
                issue_type="inconsistent_dates",
                severity="medium",
                title=f"Inconsistent dates in “{name}”",
                columns=[name],
                explanation=(
                    f"{int(valid_date.sum()):,} values are valid dates but {len(bad):,} are not "
                    "(different format or impossible dates), so the column is treated as text."
                ),
                recommendation="Use a single date format such as YYYY-MM-DD and correct the invalid entries.",
                stats={"valid_dates": int(valid_date.sum()), "invalid_values": len(bad), "examples": _examples(bad)},
            )
        ]
    return []


def check_whitespace(series: pd.Series, profile: ColumnProfile) -> list[QualityIssue]:
    if profile.detected_type != "text":
        return []
    present = series.dropna().astype(str)
    padded = present[present != present.str.strip()]
    if padded.empty:
        return []
    name = profile.column_name
    return [
        QualityIssue(
            issue_type="whitespace",
            severity="low",
            title=f"Leading or trailing spaces in “{name}”",
            columns=[name],
            explanation=(
                f"{len(padded):,} value(s) start or end with spaces. “North” and “North ” are counted as "
                "different values when grouping or filtering."
            ),
            recommendation="Trim spaces in the source data before analysis.",
            stats={"affected_values": len(padded), "examples": [repr(v) for v in _examples(padded)]},
        )
    ]


def check_inconsistent_categories(series: pd.Series, profile: ColumnProfile) -> list[QualityIssue]:
    """Categories that differ only by letter case, e.g. “North” / “north”."""
    if profile.detected_type != "text":
        return []
    present = series.dropna().astype(str).str.strip()
    present = present[present != ""]
    variants = present.groupby(present.str.casefold()).agg(lambda s: sorted(set(s)))
    groups = [v for v in variants if len(v) > 1]
    if not groups:
        return []
    name = profile.column_name
    return [
        QualityIssue(
            issue_type="inconsistent_categories",
            severity="low",
            title=f"Inconsistent capitalisation in “{name}”",
            columns=[name],
            explanation=(
                f"{len(groups):,} value(s) appear with different capitalisation, which splits one category into several."
            ),
            recommendation="Standardise the spelling (e.g. always “North”) in the source data.",
            stats={"affected_groups": len(groups), "examples": [" / ".join(g[:4]) for g in groups[:MAX_EXAMPLES]]},
        )
    ]


def check_cardinality(profile: ColumnProfile, row_count: int) -> list[QualityIssue]:
    name = profile.column_name
    if profile.detected_type not in ("text", "integer"):
        return []
    is_identifier = (
        row_count >= MIN_ROWS_FOR_IDENTIFIER
        and profile.missing_count == 0
        and profile.unique_count == row_count
    )
    if is_identifier:
        return [
            QualityIssue(
                issue_type="identifier_column",
                severity="info",
                title=f"“{name}” looks like an identifier",
                columns=[name],
                explanation="Every row has a different value, which is typical of IDs or reference numbers.",
                recommendation=(
                    "Use it to look up individual records, not for grouping or arithmetic "
                    "(an average of IDs is meaningless)."
                ),
                stats={"unique_values": profile.unique_count},
            )
        ]
    ratio = profile.unique_count / profile.non_null_count if profile.non_null_count else 0
    if profile.detected_type == "text" and profile.non_null_count >= MIN_ROWS_FOR_HIGH_CARDINALITY and ratio >= HIGH_CARDINALITY_RATIO:
        return [
            QualityIssue(
                issue_type="high_cardinality",
                severity="info",
                title=f"High-cardinality text in “{name}”",
                columns=[name],
                explanation=f"{round(ratio * 100, 1)}% of values are unique, so this is likely free text or a near-unique code.",
                recommendation="Grouping by this column will produce many tiny groups; it is better suited to search or lookup.",
                stats={"unique_values": profile.unique_count, "unique_pct": round(ratio * 100, 1)},
            )
        ]
    return []


# --------------------------------------------------------------------------- entry point


def detect_issues(frame: pd.DataFrame, profiles: list[ColumnProfile], duplicate_rows: list[int]) -> list[QualityIssue]:
    row_count = len(frame)
    issues = check_duplicates(row_count, duplicate_rows)
    positions = {p.column_name: i for i, p in enumerate(profiles)}
    for profile in profiles:
        series = frame[profile.column_name]
        issues += check_missing(profile, row_count)
        if profile.non_null_count == 0:
            continue
        issues += check_interpretation(profile)
        if not _interpretation_decided(profile):
            issues += check_inconsistent_types(series, profile)
        issues += check_non_finite(series, profile)
        issues += check_outliers(series, profile)
        issues += check_whitespace(series, profile)
        issues += check_inconsistent_categories(series, profile)
        issues += check_constant(profile)
        issues += check_cardinality(profile, row_count)

    def sort_key(issue: QualityIssue) -> tuple[int, int]:
        position = positions.get(issue.columns[0], -1) if issue.columns else -1
        return SEVERITY_ORDER[issue.severity], position

    return sorted(issues, key=sort_key)
