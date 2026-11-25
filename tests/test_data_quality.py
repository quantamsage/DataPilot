import pandas as pd

from app.schemas import ColumnInfo, DatasetProfile, QualityIssue
from app.services.profiling import build_profile


def _profile(frame: pd.DataFrame, **types: str) -> DatasetProfile:
    cols = [ColumnInfo(column_name=n, original_name=n, detected_type=t) for n, t in types.items()]
    return build_profile(frame, cols)


def _issues(profile: DatasetProfile, issue_type: str) -> list[QualityIssue]:
    return [i for i in profile.issues if i.issue_type == issue_type]


def test_clean_dataset_has_no_issues() -> None:
    frame = pd.DataFrame({"region": ["North", "South", "East", "West"] * 2, "units": [3, 5, 4, 6, 7, 8, 9, 2]})
    profile = _profile(frame, region="text", units="integer")
    assert profile.issues == []


# ------------------------------------------------------------------ missing values


def test_missing_value_severity() -> None:
    frame = pd.DataFrame(
        {
            "few": [1] * 99 + [None],  # 1%
            "some": [1] * 90 + [None] * 10,  # 10%
            "most": [1] * 40 + [None] * 60,  # 60%
            "full": list(range(100)),
        }
    )
    profile = _profile(frame, few="integer", some="integer", most="integer", full="integer")
    severities = {i.columns[0]: i.severity for i in _issues(profile, "missing_values")}
    assert severities == {"few": "low", "some": "medium", "most": "high"}
    most = next(i for i in _issues(profile, "missing_values") if i.columns == ["most"])
    assert most.stats == {"missing": 60, "missing_pct": 60.0}


def test_empty_column() -> None:
    profile = _profile(pd.DataFrame({"a": [1, 2], "b": [None, None]}), a="integer", b="text")
    empty = _issues(profile, "empty_column")
    assert len(empty) == 1 and empty[0].columns == ["b"] and empty[0].severity == "high"
    assert _issues(profile, "missing_values") == []


# ------------------------------------------------------------------ duplicates


def test_duplicate_severity() -> None:
    few = _profile(pd.DataFrame({"a": list(range(20)) + [0]}), a="integer")
    assert _issues(few, "duplicate_rows")[0].severity == "medium"  # 1 of 21 < 10%
    many = _profile(pd.DataFrame({"a": [1, 1, 1, 2]}), a="integer")
    issue = _issues(many, "duplicate_rows")[0]
    assert issue.severity == "high" and issue.stats["duplicate_rows"] == 2


# ------------------------------------------------------------------ outliers


def test_outliers_detected_with_iqr() -> None:
    values = [10, 11, 12, 10, 13, 11, 12, 10, 11, 500, -300]
    issue = _issues(_profile(pd.DataFrame({"amount": values}), amount="integer"), "outliers")[0]
    assert issue.stats["outlier_count"] == 2
    assert issue.stats["examples"] == [500.0, -300.0]  # most extreme first
    assert issue.stats["lower_bound"] < 10 < 13 < issue.stats["upper_bound"]


def test_no_outliers_for_small_or_constant_columns() -> None:
    small = _profile(pd.DataFrame({"n": [1, 2, 3, 1000]}), n="integer")
    assert _issues(small, "outliers") == []
    mostly_same = _profile(pd.DataFrame({"n": [5] * 20 + [6]}), n="integer")
    assert _issues(mostly_same, "outliers") == []


def test_outliers_ignore_non_numeric_columns() -> None:
    frame = pd.DataFrame({"flag": [0] * 10 + [1]})
    assert _issues(_profile(frame, flag="boolean"), "outliers") == []


# ------------------------------------------------------------------ inconsistent types


def test_mixed_numbers_and_text() -> None:
    frame = pd.DataFrame({"price": ["10", "12.5", "unknown", "8", "-", "11"]})
    issue = _issues(_profile(frame, price="text"), "inconsistent_type")[0]
    assert issue.severity == "medium"
    assert issue.stats["non_numeric_values"] == 2
    assert issue.stats["examples"] == ["unknown", "-"]


def test_formatted_numbers() -> None:
    frame = pd.DataFrame({"revenue": ["$1,200", "950", "$3,400.50", "12%"]})
    issue = _issues(_profile(frame, revenue="text"), "formatted_numbers")[0]
    assert issue.stats["formatted_values"] == 3
    assert _issues(_profile(frame, revenue="text"), "inconsistent_type") == []


def test_inconsistent_dates() -> None:
    frame = pd.DataFrame({"when": ["2024-01-05", "2024-02-30", "2024-03-01", "next week", "2024-04-01"]})
    issue = _issues(_profile(frame, when="text"), "inconsistent_dates")[0]
    assert issue.stats["valid_dates"] == 3
    assert issue.stats["examples"] == ["2024-02-30", "next week"]


def test_identifier_like_text_is_not_inconsistent() -> None:
    frame = pd.DataFrame({"zip": ["00123", "04567", "10001"]})
    profile = _profile(frame, zip="text")
    assert not any(i.issue_type.startswith(("inconsistent", "formatted")) for i in profile.issues)


# ------------------------------------------------------------------ other checks


def test_whitespace() -> None:
    frame = pd.DataFrame({"region": ["North", "North ", " South", "South"]})
    issue = _issues(_profile(frame, region="text"), "whitespace")[0]
    assert issue.stats["affected_values"] == 2
    assert issue.stats["examples"] == ["'North '", "' South'"]


def test_inconsistent_capitalisation() -> None:
    frame = pd.DataFrame({"region": ["North", "north", "NORTH", "South", "South"]})
    issue = _issues(_profile(frame, region="text"), "inconsistent_categories")[0]
    assert issue.stats["affected_groups"] == 1
    assert issue.stats["examples"] == ["NORTH / North / north"]


def test_constant_column() -> None:
    issue = _issues(_profile(pd.DataFrame({"country": ["KE"] * 5}), country="text"), "constant_column")[0]
    assert issue.columns == ["country"] and issue.severity == "low"


def test_identifier_and_high_cardinality() -> None:
    frame = pd.DataFrame(
        {
            "order_id": list(range(1000, 1030)),
            "comment": [f"note {i}" for i in range(28)] + ["note 0", "note 1"],
        }
    )
    profile = _profile(frame, order_id="integer", comment="text")
    assert _issues(profile, "identifier_column")[0].columns == ["order_id"]
    assert _issues(profile, "high_cardinality")[0].columns == ["comment"]


def test_issues_sorted_by_severity() -> None:
    frame = pd.DataFrame({"a": ["x "] * 4 + [None] * 6, "b": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]})
    profile = _profile(frame, a="text", b="integer")
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    ranks = [order[i.severity] for i in profile.issues]
    assert ranks == sorted(ranks)
    assert profile.issues[0].severity == "high"


def test_quality_checks_do_not_modify_data() -> None:
    frame = pd.DataFrame({"region": [" North", "north", None], "n": [1, 2, 1000]})
    before = frame.copy()
    _profile(frame, region="text", n="integer")
    pd.testing.assert_frame_equal(frame, before)
