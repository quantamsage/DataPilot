from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import Dataset, User
from app.services import dataset_storage
from app.services.dataset_service import (
    DatasetUploadError,
    create_dataset,
    delete_dataset,
    get_dataset_for_user,
    get_preview,
    list_datasets,
)
from tests.helpers import SALES_CSV, make_csv


@pytest.fixture
def databases(settings: Settings) -> Iterator[Databases]:
    dbs = Databases(settings.app_database_path, settings.datasets_database_path)
    dbs.create_tables()
    yield dbs
    dbs.dispose()


@pytest.fixture
def db(databases: Databases) -> Iterator[Session]:
    yield from databases.session()


def _user(db: Session, email: str) -> User:
    user = User(email=email, password_hash="x")
    db.add(user)
    db.commit()
    return user


def test_create_dataset_stores_table_and_metadata(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)

    assert dataset.name == "sales"
    assert dataset.original_filename == "sales.csv"
    assert dataset.row_count == 5
    assert dataset.column_count == 7
    assert dataset_storage.TABLE_NAME_RE.fullmatch(dataset.table_name)
    assert [c.column_name for c in dataset.columns][:3] == ["order_id", "product", "region"]
    assert dataset_storage.table_exists(databases.datasets_engine, dataset.table_name)
    assert dataset_storage.count_rows(databases.datasets_engine, dataset.table_name) == 5


def test_dataset_tables_are_not_in_app_database(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    dataset = create_dataset(db, databases.datasets_engine, user, "sales.csv", SALES_CSV)
    assert not dataset_storage.table_exists(databases.app_engine, dataset.table_name)
    assert not dataset_storage.table_exists(databases.datasets_engine, "ds_" + "0" * 32)


def test_each_upload_gets_its_own_table(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    first = create_dataset(db, databases.datasets_engine, user, "a.csv", make_csv(3))
    second = create_dataset(db, databases.datasets_engine, user, "a.csv", make_csv(7))
    assert first.table_name != second.table_name
    assert dataset_storage.count_rows(databases.datasets_engine, first.table_name) == 3
    assert dataset_storage.count_rows(databases.datasets_engine, second.table_name) == 7


def test_custom_display_name_and_path_in_filename(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    dataset = create_dataset(
        db, databases.datasets_engine, user, "C:\\Users\\me\\q1.csv", make_csv(2), display_name="  Q1 numbers "
    )
    assert dataset.original_filename == "q1.csv"
    assert dataset.name == "Q1 numbers"


def test_invalid_upload_leaves_nothing_behind(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    with pytest.raises(DatasetUploadError):
        create_dataset(db, databases.datasets_engine, user, "bad.csv", b"")
    assert list_datasets(db, user) == []


def test_metadata_failure_drops_created_table(
    db: Session, databases: Databases, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = _user(db, "a@example.com")
    created: list[str] = []
    real_new_table_name = dataset_storage.new_table_name

    def tracking_new_table_name() -> str:
        created.append(real_new_table_name())
        return created[-1]

    def failing_commit() -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(dataset_storage, "new_table_name", tracking_new_table_name)
    monkeypatch.setattr(db, "commit", failing_commit)
    with pytest.raises(RuntimeError):
        create_dataset(db, databases.datasets_engine, user, "a.csv", make_csv(2))
    assert not dataset_storage.table_exists(databases.datasets_engine, created[0])


def test_ownership_lookup(db: Session, databases: Databases) -> None:
    alice = _user(db, "alice@example.com")
    bob = _user(db, "bob@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "a.csv", make_csv(2))

    assert get_dataset_for_user(db, alice, dataset.id) is not None
    assert get_dataset_for_user(db, bob, dataset.id) is None
    assert list_datasets(db, bob) == []


def test_preview_pagination(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    dataset = create_dataset(db, databases.datasets_engine, user, "a.csv", make_csv(25))

    page2 = get_preview(databases.datasets_engine, dataset, page=2, page_size=10)
    assert page2.rows[0] == [11, 110]
    assert len(page2.rows) == 10
    assert page2.total_pages == 3
    assert page2.has_previous and page2.has_next

    last = get_preview(databases.datasets_engine, dataset, page=99, page_size=10)  # clamped
    assert last.page == 3
    assert len(last.rows) == 5
    assert (last.first_row_number, last.last_row_number) == (21, 25)

    first = get_preview(databases.datasets_engine, dataset, page=-1, page_size=10)
    assert first.page == 1 and not first.has_previous


def test_delete_dataset_removes_table_and_metadata(db: Session, databases: Databases) -> None:
    user = _user(db, "a@example.com")
    dataset = create_dataset(db, databases.datasets_engine, user, "a.csv", make_csv(2))
    dataset_id, table_name = dataset.id, dataset.table_name

    delete_dataset(db, databases.datasets_engine, dataset)
    assert db.get(Dataset, dataset_id) is None
    assert not dataset_storage.table_exists(databases.datasets_engine, table_name)


def test_storage_rejects_unsafe_table_names(databases: Databases) -> None:
    for bad in ["users", "ds_123; DROP TABLE users", 'ds_"x"', "sqlite_master"]:
        with pytest.raises(ValueError):
            dataset_storage.count_rows(databases.datasets_engine, bad)
