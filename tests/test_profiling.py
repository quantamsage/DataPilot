from collections.abc import Iterator

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import DataProfile, User
from app.schemas import ColumnInfo, DatasetProfile
from app.services import profiling
from app.services.dataset_service import create_dataset
from app.services.profile_service import get_or_create_profile
from app.services.profiling import build_profile
from tests.helpers import SALES_CSV


def _cols(**types: str) -> list[ColumnInfo]:
    return [ColumnInfo(column_name=n, original_name=n.title(), detected_type=t) for n, t in types.items()]


def _col(profile: DatasetProfile, name: str):
    return next(c for c in profile.columns if c.column_name == name)


# ------------------------------------------------------------------ build_profile


def test_basic_counts_and_missing_values() -> None:
    frame = pd.DataFrame({"a": [1, None, 3, None], "b": ["x", "y", None, "y"]})
    profile = build_profile(frame, _cols(a="integer", b="text"))

    assert (profile.row_count, profile.column_count, profile.total_cells) == (4, 2, 8)
    assert profile.missing_cells == 3
    assert profile.missing_cells_pct == 37.5
    a, b = _col(profile, "a"), _col(profile, "b")
    assert (a.missing_count, a.missing_pct, a.non_null_count) == (2, 50.0, 2)
    assert (b.missing_count, b.unique_count) == (1, 2)


def test_numeric_statistics() -> None:
    frame = pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0, None]})
    stats = _col(build_profile(frame, _cols(n="float")), "n").numeric
    assert stats is not None
    assert (stats.min, stats.max, stats.mean, stats.median) == (1.0, 4.0, 2.5, 2.5)
    assert (stats.q1, stats.q3) == (1.75, 3.25)
    assert stats.std == pytest.approx(1.290994, abs=1e-6)


def test_single_value_has_no_std() -> None:
    stats = _col(build_profile(pd.DataFrame({"n": [5]}), _cols(n="integer")), "n").numeric
    assert stats is not None and stats.std is None and stats.min == stats.max == 5


def test_datetime_min_max() -> None:
    frame = pd.DataFrame({"d": ["2024-03-01", "2023-12-31", None, "2024-01-15 10:00:00"]})
    dates = _col(build_profile(frame, _cols(d="datetime")), "d").dates
    assert dates is not None
    assert (dates.min, dates.max) == ("2023-12-31", "2024-03-01")


def test_boolean_counts() -> None:
    frame = pd.DataFrame({"flag": [1, 0, 1, None]})
    stats = _col(build_profile(frame, _cols(flag="boolean")), "flag").boolean
    assert stats is not None and (stats.true_count, stats.false_count) == (2, 1)


def test_top_values_for_text_columns() -> None:
    frame = pd.DataFrame({"product": ["Widget", "Gadget", "Widget", "Gizmo", "Widget", "Gadget"]})
    col = _col(build_profile(frame, _cols(product="text")), "product")
    assert col.unique_count == 3
    assert [(v.value, v.count) for v in col.top_values] == [("Widget", 3), ("Gadget", 2), ("Gizmo", 1)]


def test_duplicate_records() -> None:
    frame = pd.DataFrame({"a": [1, 2, 1, 1], "b": ["x", "y", "x", "z"]})
    profile = build_profile(frame, _cols(a="integer", b="text"))
    assert profile.duplicate_row_count == 1
    assert profile.duplicate_row_pct == 25.0
    issue = next(i for i in profile.issues if i.issue_type == "duplicate_rows")
    assert issue.stats["example_rows"] == [3]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_profile_is_json_serialisable() -> None:
    frame = pd.DataFrame({"n": [float("nan"), float("inf"), 1.0]})
    profile = build_profile(frame, _cols(n="float"))
    restored = DatasetProfile.model_validate(profile.model_dump(mode="json"))
    assert restored == profile
    col = _col(profile, "n")
    assert col.numeric is not None
    assert col.numeric.mean == col.numeric.min == col.numeric.max == 1.0
    assert col.numeric.std is None
    assert col.non_null_count == 2 and col.missing_count == 1
    assert next(i for i in profile.issues if i.issue_type == "non_finite_values").stats == {"non_finite_count": 1}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_all_infinite_values_have_no_numeric_stats() -> None:
    profile = build_profile(pd.DataFrame({"n": [float("inf"), float("-inf")]}), _cols(n="float"))
    assert _col(profile, "n").numeric is None
    assert next(i for i in profile.issues if i.issue_type == "non_finite_values").stats == {"non_finite_count": 2}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_outliers_use_only_finite_values() -> None:
    values = [1, 2, 3, 4, 5, 6, 7, 100, float("inf"), float("-inf")]
    frame = pd.DataFrame({"n": values})
    profile = build_profile(frame, _cols(n="float"))
    issue = next(i for i in profile.issues if i.issue_type == "outliers")
    assert issue.stats["outlier_count"] == 1
    assert issue.stats["outlier_pct"] == 12.5
    assert frame["n"].tolist() == values


# ------------------------------------------------------------------ storage integration


@pytest.fixture
def databases(settings: Settings) -> Iterator[Databases]:
    dbs = Databases(settings.app_database_path, settings.datasets_database_path)
    dbs.create_tables()
    yield dbs
    dbs.dispose()


@pytest.fixture
def db(databases: Databases) -> Iterator[Session]:
    yield from databases.session()


@pytest.fixture
def user(db: Session) -> User:
    u = User(email="a@example.com", password_hash="x")
    db.add(u)
    db.commit()
    return u


def test_profile_created_on_upload(db: Session, databases: Databases, user: User) -> None:
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)
    assert dataset.profile is not None
    profile = DatasetProfile.model_validate(dataset.profile.profile_data)
    assert profile.row_count == 5
    assert _col(profile, "units_sold").missing_count == 1
    assert _col(profile, "unit_price").numeric.max == 10.0  # type: ignore[union-attr]
    assert _col(profile, "order_date").dates.min == "2024-01-05"  # type: ignore[union-attr]


def test_profile_created_lazily_for_existing_dataset(db: Session, databases: Databases, user: User) -> None:
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)
    db.delete(dataset.profile)  # simulate a dataset uploaded before profiling existed
    db.commit()
    db.refresh(dataset)
    assert dataset.profile is None

    profile = get_or_create_profile(db, databases.datasets_engine, dataset)
    assert profile is not None and profile.row_count == 5
    assert db.query(DataProfile).filter_by(dataset_id=dataset.id).count() == 1


def test_outdated_profile_is_recomputed(
    db: Session, databases: Databases, user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)
    monkeypatch.setattr("app.services.profile_service.PROFILE_VERSION", profiling.PROFILE_VERSION + 1)
    monkeypatch.setattr("app.services.profiling.PROFILE_VERSION", profiling.PROFILE_VERSION + 1)
    profile = get_or_create_profile(db, databases.datasets_engine, dataset)
    assert profile is not None
    db.refresh(dataset)
    assert dataset.profile.profile_data["version"] == profiling.PROFILE_VERSION  # patched value
    assert db.query(DataProfile).count() == 1


def test_profiling_failure_does_not_block_upload(
    db: Session, databases: Databases, user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("app.services.dataset_service.compute_profile", broken)
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)
    assert dataset.id is not None and dataset.profile is None
