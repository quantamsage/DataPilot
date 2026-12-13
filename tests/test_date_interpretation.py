"""Date interpretation: no silent regional assumptions, every date validated."""

import pandas as pd
import pytest

from app.services.interpretation import interpret_column


def _interp(values: list[str], **kwargs):
    return interpret_column(pd.Series(values, dtype=object), **kwargs)


def test_iso_dates_are_unambiguous() -> None:
    result = _interp(["2024-01-05", "2024-12-31"])
    assert result.detected_type == "datetime"
    assert result.values.tolist() == ["2024-01-05", "2024-12-31"]
    assert result.originals is None  # stored exactly as written


def test_iso_with_times_keeps_the_time() -> None:
    result = _interp(["2024-01-05 10:30", "2024-01-06 00:00"])
    assert result.values.tolist() == ["2024-01-05 10:30:00", "2024-01-06 00:00:00"]


def test_midnight_only_times_are_dates() -> None:
    result = _interp(["2021-03-01 00:00:00", "2021-03-02 00:00:00"], native="datetime")
    assert result.values.tolist() == ["2021-03-01", "2021-03-02"]
    assert result.originals is None


def test_a_value_above_12_proves_day_first() -> None:
    result = _interp(["13/01/2024", "05/02/2024"])
    assert result.detected_type == "datetime"
    assert result.values.tolist() == ["2024-01-13", "2024-02-05"]
    assert "day-month-year" in result.rule
    assert result.originals.tolist() == ["13/01/2024", "05/02/2024"]


def test_a_value_above_12_proves_month_first() -> None:
    result = _interp(["01/13/2024", "02/05/2024"])
    assert result.values.tolist() == ["2024-01-13", "2024-02-05"]
    assert "month-day-year" in result.rule


def test_ambiguous_dates_are_flagged_not_guessed() -> None:
    result = _interp(["01/02/2025", "03/04/2025"])
    assert result.detected_type == "text"
    assert result.issue == "ambiguous_dates"
    assert result.restriction == "strict"
    assert result.values.tolist() == ["01/02/2025", "03/04/2025"]


def test_declared_order_resolves_ambiguity() -> None:
    assert _interp(["01/02/2025"], date_order="day_first").values.tolist() == ["2025-02-01"]
    assert _interp(["01/02/2025"], date_order="month_first").values.tolist() == ["2025-01-02"]


def test_value_contradicting_the_declared_order_is_flagged() -> None:
    result = _interp(["01/02/2025", "01/13/2025"], date_order="day_first")
    assert result.detected_type == "text"
    # 01/13/2025 is impossible day-first: month 13.
    assert result.issue in ("contradictory_dates", "invalid_dates")


def test_contradictory_orders_are_flagged() -> None:
    result = _interp(["13/01/2024", "01/13/2024"])
    assert result.issue == "contradictory_dates"


def test_same_day_and_month_is_not_ambiguous() -> None:
    result = _interp(["01/01/2024", "02/02/2024"])
    assert result.detected_type == "datetime"
    assert result.values.tolist() == ["2024-01-01", "2024-02-02"]


@pytest.mark.parametrize(
    ("values", "issue"),
    [
        (["31/02/2024", "15/01/2024"], "invalid_dates"),  # no 31 February
        (["29/02/2023", "15/01/2023"], "invalid_dates"),  # 2023 is not a leap year
        (["2024-02-30", "2024-03-01"], "invalid_dates"),
        (["2023-02-29"], "invalid_dates"),
        (["01/02/24", "13/02/24"], "two_digit_year"),  # century unknown
        (["2024-01-05", "05/01/2024"], "mixed_date_formats"),
        (["2024-01-05", "next week", "2024-01-07"], "invalid_dates"),
    ],
)
def test_invalid_and_unsupported_dates_are_flagged(values: list[str], issue: str) -> None:
    result = _interp(values)
    assert result.detected_type == "text"
    assert result.issue == issue
    assert result.restriction == "strict"


def test_leap_day_in_a_leap_year_is_valid() -> None:
    result = _interp(["29/02/2024", "15/01/2024"])
    assert result.values.tolist() == ["2024-02-29", "2024-01-15"]


def test_dots_and_dashes_work_like_slashes() -> None:
    assert _interp(["13.01.2024", "05.02.2024"]).values.tolist() == ["2024-01-13", "2024-02-05"]
    assert _interp(["13-01-2024", "05-02-2024"]).values.tolist() == ["2024-01-13", "2024-02-05"]


def test_missing_dates_stay_missing() -> None:
    result = _interp(["13/01/2024", "", "NA"])
    assert result.values.tolist() == ["2024-01-13", None, None]


def test_day_month_dates_with_times() -> None:
    result = _interp(["13/01/2024 08:15", "14/01/2024 17:45:30"])
    assert result.values.tolist() == ["2024-01-13 08:15:00", "2024-01-14 17:45:30"]


def test_invalid_time_is_an_invalid_date() -> None:
    assert _interp(["2024-01-05 25:00", "2024-01-06"]).issue == "invalid_dates"


def test_invalid_date_reason_names_the_value() -> None:
    assert "“29/02/2023”" in _interp(["29/02/2023", "15/01/2023"]).reason
    assert "“next week”" in _interp(["2024-01-05", "next week", "2024-01-07"]).reason
