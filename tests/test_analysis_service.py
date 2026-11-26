"""Persisting analysis history and keeping it private to its owner."""

from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import AnalysisHistory, User
from app.services.ai_provider import AIProviderError
from app.services.analysis_service import QuestionError, ask_question, clean_question, list_history
from app.services.dataset_service import create_dataset, delete_dataset
from tests.fakes import FakeProvider, cannot, sql
from tests.helpers import SALES_CSV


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


def _ask(db, databases, settings, user, dataset, provider, question="How many orders are there?"):
    return ask_question(db, databases.datasets_engine, settings, provider, user, dataset, question)


def test_answered_question_is_stored(db, databases, settings) -> None:
    alice = _user(db, "alice@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "sales.csv", SALES_CSV)
    provider = FakeProvider(
        sql_replies=[sql("SELECT COUNT(*) AS orders FROM dataset")],
        explanation={"explanation": "There are 5 orders."},
    )

    entry = _ask(db, databases, settings, alice, dataset, provider)
    db.expire_all()
    stored = db.get(AnalysisHistory, entry.id)
    assert stored.status == "answered"
    assert stored.question == "How many orders are there?"
    assert stored.generated_sql == "SELECT COUNT(*) AS orders FROM dataset"
    assert stored.query_results["columns"] == ["orders"]
    assert stored.query_results["rows"] == [[5]]
    assert stored.ai_explanation == "There are 5 orders."
    assert stored.attempt_count == 1 and stored.error_message is None
    assert stored.user_id == alice.id and stored.dataset_id == dataset.id


def test_failed_and_unanswerable_outcomes_are_stored(db, databases, settings) -> None:
    alice = _user(db, "alice@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "sales.csv", SALES_CSV)

    unanswerable = _ask(db, databases, settings, alice, dataset, FakeProvider(sql_replies=[cannot("No profit column.")]))
    assert unanswerable.status == "unanswerable" and unanswerable.ai_explanation == "No profit column."
    assert unanswerable.query_results is None

    failing = FakeProvider(sql_replies=lambda _m: sql("DROP TABLE dataset"))
    failed = _ask(db, databases, settings, alice, dataset, failing)
    assert failed.status == "failed"
    assert failed.attempt_count == settings.ai_max_corrections + 1
    assert failed.ai_explanation is None and "Only SELECT" in failed.error_message

    errored = _ask(db, databases, settings, alice, dataset, FakeProvider(sql_replies=[AIProviderError("AI down")]))
    assert errored.status == "error" and errored.error_message == "AI down" and errored.attempt_count == 1


def test_history_is_private_and_newest_first(db, databases, settings) -> None:
    alice = _user(db, "alice@example.com")
    bob = _user(db, "bob@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "sales.csv", SALES_CSV)
    for q in ("first question", "second question"):
        _ask(db, databases, settings, alice, dataset, FakeProvider(sql_replies=[sql("SELECT 1")]), question=q)

    assert [h.question for h in list_history(db, alice, dataset)] == ["second question", "first question"]
    assert list_history(db, bob, dataset) == []


def test_cannot_ask_about_another_users_dataset(db, databases, settings) -> None:
    alice = _user(db, "alice@example.com")
    bob = _user(db, "bob@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "sales.csv", SALES_CSV)
    provider = FakeProvider(sql_replies=[sql("SELECT 1")])
    with pytest.raises(PermissionError):
        _ask(db, databases, settings, bob, dataset, provider)
    assert provider.calls == []


def test_deleting_dataset_deletes_history(db, databases, settings) -> None:
    alice = _user(db, "alice@example.com")
    dataset = create_dataset(db, databases.datasets_engine, alice, "sales.csv", SALES_CSV)
    _ask(db, databases, settings, alice, dataset, FakeProvider(sql_replies=[sql("SELECT 1")]))
    delete_dataset(db, databases.datasets_engine, dataset)
    assert db.query(AnalysisHistory).count() == 0


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_rejects_empty_questions(question: str) -> None:
    with pytest.raises(QuestionError, match="type a question"):
        clean_question(question, 100)


def test_rejects_long_questions_and_normalizes_whitespace() -> None:
    with pytest.raises(QuestionError, match="at most 10"):
        clean_question("x" * 11, 10)
    assert clean_question("  top   5\nproducts ", 100) == "top 5 products"
