"""Datasets uploaded before Phase 2: readable without migration, but no longer silently wrong."""

from collections.abc import Iterator

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import DataProfile, Dataset, DatasetColumn, User
from app.services import dataset_storage
from app.services.analysis_service import ask_question, restricted_columns
from app.services.file_parser import ParsedColumn
from app.services.legacy import classify_legacy_columns
from app.services.profile_service import dataset_columns, get_or_create_profile
from tests.fakes import FakeProvider, sql

# What the pre-Phase 2 parser stored for this file: "1,200" stayed text, codes with
# leading zeros stayed text, units became integers, dates were converted to ISO.
LEGACY_COLUMNS = [
    ParsedColumn("region", "Region", "text"),
    ParsedColumn("revenue", "Revenue", "text"),
    ParsedColumn("code", "Code", "text"),
    ParsedColumn("units", "Units", "integer"),
    ParsedColumn("order_date", "Order Date", "datetime"),
]
LEGACY_ROWS = pd.DataFrame(
    {
        "region": ["North", "South", "East"],
        "revenue": ["1,200", "3,450", "10,000"],
        "code": ["007", "010", "100"],
        "units": pd.array([1, 2, 3], dtype="Int64"),
        "order_date": ["2024-01-02", "2024-02-03", "2024-03-04"],
    }
)


def make_legacy_dataset(db: Session, engine, user: User) -> Dataset:
    table = dataset_storage.new_table_name()
    dataset_storage.create_table(engine, table, LEGACY_COLUMNS, LEGACY_ROWS)
    dataset = Dataset(
        user_id=user.id, name="old", original_filename="old.csv", table_name=table,
        row_count=3, column_count=len(LEGACY_COLUMNS),
        columns=[
            DatasetColumn(position=i, column_name=c.column_name, original_name=c.original_name, detected_type=c.detected_type)
            for i, c in enumerate(LEGACY_COLUMNS)
        ],
    )
    # A profile stored by the old version: must be recomputed, not trusted.
    dataset.profile = DataProfile(profile_data={"version": 1})
    db.add(dataset)
    db.commit()
    return dataset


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
    account = User(email="a@example.com", password_hash="x")
    db.add(account)
    db.commit()
    return account


def _table_rows(databases: Databases, table: str) -> list[tuple]:
    with databases.datasets_engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(f'SELECT * FROM "{table}" ORDER BY rowid'))]


def test_legacy_dataset_is_still_vulnerable_without_safeguard(db, databases, user) -> None:
    """Verification step: the stored data still produces the original wrong answer in SQLite."""
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    with databases.datasets_engine.connect() as conn:
        assert conn.execute(text(f'SELECT SUM(revenue) FROM "{dataset.table_name}"')).scalar() == 14.0


def test_classification_records_restrictions_without_touching_the_table(db, databases, user) -> None:
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    before = _table_rows(databases, dataset.table_name)

    assert classify_legacy_columns(db, databases.datasets_engine, dataset) is True
    columns = {c.column_name: c.interpretation for c in dataset.columns}
    assert columns["revenue"]["issue"] == "legacy_text_numbers"
    assert columns["revenue"]["restriction"] == "strict"
    assert "Re-upload" in columns["revenue"]["reason"]
    assert columns["code"]["restriction"] == "identifier"
    assert columns["region"] == {"status": "legacy"}
    assert columns["units"] == {"status": "legacy"}
    assert columns["order_date"]["issue"] == "legacy_dates"
    assert "restriction" not in columns["order_date"]

    assert _table_rows(databases, dataset.table_name) == before  # no data migration
    assert classify_legacy_columns(db, databases.datasets_engine, dataset) is False  # once only


def test_profile_is_recomputed_and_reports_the_reupload(db, databases, user) -> None:
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    profile = get_or_create_profile(db, databases.datasets_engine, dataset)
    assert profile is not None and profile.version == 3
    legacy = [i for i in profile.issues if i.issue_type == "legacy_text_numbers"]
    assert len(legacy) == 1 and legacy[0].severity == "high" and legacy[0].columns == ["revenue"]
    assert legacy[0].stats["examples"] == ["1,200", "3,450", "10,000"]
    assert not [i for i in profile.issues if i.issue_type == "formatted_numbers"]  # not reported twice
    assert [i.columns for i in profile.issues if i.issue_type == "legacy_dates"] == [["order_date"]]


def test_sum_on_legacy_column_is_refused(db, databases, user, settings) -> None:
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    provider = FakeProvider(sql_replies=[sql("SELECT SUM(revenue) FROM dataset")] * 3)
    entry = ask_question(db, databases.datasets_engine, settings, provider, user, dataset, "Total revenue?")
    assert entry.status == "failed"
    assert entry.query_results is None
    assert "revenue" in entry.error_message
    # The AI was told about the restriction before it wrote any SQL.
    first_prompt = provider.sql_calls[0].user_message
    assert '"restricted": "text_only"' in first_prompt and "Re-upload" in first_prompt


def test_safe_queries_on_legacy_dataset_still_work(db, databases, user, settings) -> None:
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    provider = FakeProvider(sql_replies=[sql("SELECT region, SUM(units) AS total FROM dataset GROUP BY region ORDER BY region")])
    entry = ask_question(db, databases.datasets_engine, settings, provider, user, dataset, "Units by region?")
    assert entry.status == "answered"
    assert entry.query_results["rows"] == [["East", 3], ["North", 1], ["South", 2]]


def test_unclassified_text_columns_are_treated_as_strict(db, databases, user) -> None:
    """If classification could not run, the validator still assumes the worst for text."""
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)
    restricted = restricted_columns(dataset_columns(dataset))
    assert restricted == {"region": "strict", "revenue": "strict", "code": "strict"}


def test_classification_failure_does_not_break_the_page(db, databases, user, monkeypatch) -> None:
    dataset = make_legacy_dataset(db, databases.datasets_engine, user)

    def broken(*args, **kwargs):
        raise RuntimeError("table unreadable")

    monkeypatch.setattr("app.services.profile_service.classify_legacy_columns", broken)
    get_or_create_profile(db, databases.datasets_engine, dataset)
    assert all(c.interpretation is None for c in dataset.columns)
    assert "revenue" in restricted_columns(dataset_columns(dataset))


# --------------------------------------------------------------------- pages


def _legacy_via_app(app: FastAPI) -> int:
    databases = app.state.databases
    with databases.session_factory() as session:
        user = session.query(User).filter_by(email="alice@example.com").one()
        return make_legacy_dataset(session, databases.datasets_engine, user).id


def test_detail_page_shows_reupload_requirement(app: FastAPI, auth_client: TestClient) -> None:
    dataset_id = _legacy_via_app(app)
    page = auth_client.get(f"/datasets/{dataset_id}").text
    assert 'data-testid="reupload-required"' in page
    assert "Re-upload needed for calculations" in page
    assert 'data-testid="legacy-dates"' in page


def test_analyze_and_quality_pages_show_it_too(app: FastAPI, auth_client: TestClient) -> None:
    dataset_id = _legacy_via_app(app)
    assert 'data-testid="reupload-required"' in auth_client.get(f"/datasets/{dataset_id}/analyze").text
    quality = auth_client.get(f"/datasets/{dataset_id}/quality").text
    assert "Calculations blocked on “revenue”: re-upload needed" in quality
