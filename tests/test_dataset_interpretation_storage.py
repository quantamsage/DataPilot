"""Storage of interpreted columns: units, interpretation metadata, originals, declarations."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases, add_missing_columns
from app.models import Dataset, DatasetColumn, User
from app.services.dataset_service import create_dataset, get_preview

REVENUE_CSV = b'region,revenue\nNorth,"1,200"\nSouth,"3,450"\nEast,"10,000"\n'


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


def _sql(databases: Databases, sql: str) -> list[tuple]:
    with databases.datasets_engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(sql))]


def _columns(dataset: Dataset) -> dict[str, DatasetColumn]:
    return {c.column_name: c for c in dataset.columns}


def test_ambiguous_column_is_stored_as_text_with_reason(db: Session, databases: Databases, user: User) -> None:
    dataset = create_dataset(db, databases.datasets_engine, user, "rev.csv", REVENUE_CSV)
    revenue = _columns(dataset)["revenue"]
    assert revenue.detected_type == "text"
    assert revenue.interpretation["issue"] == "ambiguous_number_format"
    assert revenue.interpretation["restriction"] == "strict"
    assert "1,200" in revenue.interpretation["reason"]
    assert _sql(databases, f"SELECT revenue FROM {dataset.table_name}") == [("1,200",), ("3,450",), ("10,000",)]


def test_declared_format_stores_exact_integers_and_originals(db: Session, databases: Databases, user: User) -> None:
    dataset = create_dataset(
        db, databases.datasets_engine, user, "rev.csv", REVENUE_CSV, number_format="dot_decimal"
    )
    columns = _columns(dataset)
    assert columns["revenue"].detected_type == "integer"
    assert columns["revenue"].interpretation["original_column"] == "revenue_original"
    assert columns["revenue_original"].interpretation["status"] == "original"
    assert dataset.column_count == 2  # the companion column is not part of the file
    assert _sql(databases, f"SELECT SUM(revenue), typeof(SUM(revenue)) FROM {dataset.table_name}") == [(14650, "integer")]
    assert _sql(databases, f"SELECT revenue_original FROM {dataset.table_name}") == [("1,200",), ("3,450",), ("10,000",)]


def test_units_are_stored(db: Session, databases: Databases, user: User) -> None:
    content = b"item,price,share\nA,KSh 1500.50,10%\nB,KSh 99.95,2.5%\n"
    dataset = create_dataset(db, databases.datasets_engine, user, "p.csv", content)
    columns = _columns(dataset)
    assert columns["price"].unit == "KSh"
    assert columns["share"].unit == "%"
    assert columns["item"].unit is None
    assert _sql(databases, f"SELECT price, share FROM {dataset.table_name}") == [(1500.5, 10.0), (99.95, 2.5)]


def test_missing_values_stay_null_not_zero(db: Session, databases: Databases, user: User) -> None:
    content = b"id,amount\n1,\"1,234.50\"\n2,\n3,NA\n4,0\n5,-0.5\n"
    dataset = create_dataset(db, databases.datasets_engine, user, "m.csv", content)
    rows = _sql(databases, f"SELECT amount, amount_original FROM {dataset.table_name}")
    assert rows == [(1234.5, "1,234.50"), (None, None), (None, None), (0.0, "0"), (-0.5, "-0.5")]
    assert _sql(databases, f"SELECT COUNT(amount), SUM(amount) FROM {dataset.table_name}") == [(3, 1234.0)]


def test_preview_shows_interpretation(db: Session, databases: Databases, user: User) -> None:
    dataset = create_dataset(
        db, databases.datasets_engine, user, "rev.csv", REVENUE_CSV, number_format="dot_decimal"
    )
    page = get_preview(databases.datasets_engine, dataset, page=1, page_size=10)
    revenue = next(c for c in page.columns if c.column_name == "revenue")
    assert revenue.status == "converted"
    assert next(c for c in page.columns if c.column_name == "revenue_original").is_original


def test_old_app_database_gains_unit_and_interpretation(tmp_path: Path) -> None:
    app_db = tmp_path / "old_app.db"
    dbs = Databases(app_db, tmp_path / "old_datasets.db")
    dbs.create_tables()
    dbs.dispose()
    conn = sqlite3.connect(app_db)
    conn.execute("ALTER TABLE dataset_columns DROP COLUMN unit")
    conn.execute("ALTER TABLE dataset_columns DROP COLUMN interpretation")
    conn.execute("INSERT INTO users (email, password_hash, created_at) VALUES ('a@b.co', 'x', '2026-01-01')")
    conn.execute(
        "INSERT INTO datasets (user_id, name, original_filename, table_name, row_count, column_count, uploaded_at) "
        "VALUES (1, 'd', 'd.csv', 'ds_" + "0" * 32 + "', 1, 1, '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO dataset_columns (dataset_id, position, column_name, original_name, detected_type) "
        "VALUES (1, 0, 'revenue', 'Revenue', 'text')"
    )
    conn.commit()
    conn.close()

    upgraded = Databases(app_db, tmp_path / "old_datasets.db")
    upgraded.create_tables()
    with upgraded.session_factory() as session:
        column = session.query(DatasetColumn).one()
        assert column.column_name == "revenue"
        assert column.unit is None and column.interpretation is None  # "not recorded", not "fine"
    assert add_missing_columns(upgraded.app_engine) == []
    upgraded.dispose()


# --------------------------------------------------------------------- upload page


def _upload(client: TestClient, content: bytes, **fields: str):
    return client.post(
        "/datasets/upload",
        data={"name": "", **fields},
        files={"file": ("rev.csv", content, "text/csv")},
        follow_redirects=False,
    )


def test_upload_page_offers_format_declarations(auth_client: TestClient) -> None:
    page = auth_client.get("/datasets/upload").text
    assert 'name="number_format"' in page and 'name="date_order"' in page
    assert "dot_decimal" in page and "day_first" in page


def test_upload_with_declared_number_format(auth_client: TestClient) -> None:
    response = _upload(auth_client, REVENUE_CSV, number_format="dot_decimal")
    assert response.status_code == 303
    detail = auth_client.get(response.headers["location"])
    assert detail.status_code == 200
    assert "revenue_original" in detail.text


def test_upload_rejects_unknown_declaration(auth_client: TestClient) -> None:
    response = _upload(auth_client, REVENUE_CSV, number_format="server_locale")
    assert response.status_code == 400
    assert "number format" in response.text
