"""The /datasets/{id}/analyze page with a scripted AI provider."""

import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models import AnalysisHistory
from tests.fakes import FakeProvider, cannot, sql
from tests.helpers import SALES_CSV
from tests.test_datasets_api import dataset_id_from, upload


@pytest.fixture
def provider(app: FastAPI) -> FakeProvider:
    fake = FakeProvider()
    app.state.ai_provider = fake
    return fake


def _ask(client: TestClient, dataset_id: int, question: str):
    return client.post(f"/datasets/{dataset_id}/analyze", data={"question": question}, follow_redirects=False)


def test_page_without_ai_configured(auth_client: TestClient, app: FastAPI) -> None:
    assert app.state.ai_provider is None  # test settings have no key
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))

    page = auth_client.get(f"/datasets/{dataset_id}/analyze")
    assert page.status_code == 200
    assert "AI analysis is not configured" in page.text
    assert "disabled" in page.text

    response = _ask(auth_client, dataset_id, "How many rows?")
    assert response.status_code == 503
    assert "Set ANTHROPIC_API_KEY" in response.text


def test_tab_links_to_analysis(auth_client: TestClient) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    assert f'href="/datasets/{dataset_id}/analyze"' in auth_client.get(f"/datasets/{dataset_id}").text


def test_ask_and_see_answer(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql("SELECT product, SUM(units_sold * unit_price) AS revenue FROM dataset GROUP BY product ORDER BY revenue DESC")]
    provider.explanation = {"explanation": "Gadget brought in the most revenue."}

    response = _ask(auth_client, dataset_id, "Which product generated the most revenue?")
    assert response.status_code == 303
    assert re.fullmatch(rf"/datasets/{dataset_id}/analyze#analysis-\d+", response.headers["location"])

    page = auth_client.get(f"/datasets/{dataset_id}/analyze")
    assert "Which product generated the most revenue?" in page.text
    assert "Gadget brought in the most revenue." in page.text
    assert "<details" in page.text and "SUM(units_sold * unit_price)" in page.text
    assert "<th>revenue</th>" in page.text
    assert "3 rows returned" in page.text
    assert "ds_" not in page.text  # internal table name never shown


def test_unanswerable_and_failed_answers_are_shown(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [cannot("There is no customer column in this dataset.")]
    _ask(auth_client, dataset_id, "Who is our best customer?")
    provider.sql_replies = lambda _m: sql("SELECT * FROM users")
    _ask(auth_client, dataset_id, "Show me the users")

    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text
    assert "There is no customer column in this dataset." in page
    assert "can&#39;t answer" in page
    assert "query failed" in page and "Unknown table" in page


def test_empty_and_too_long_questions(auth_client: TestClient, provider: FakeProvider, settings) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    empty = _ask(auth_client, dataset_id, "   ")
    assert empty.status_code == 400 and "type a question" in empty.text
    too_long = _ask(auth_client, dataset_id, "x" * (settings.max_question_length + 1))
    assert too_long.status_code == 400 and "at most" in too_long.text
    assert provider.calls == []


def test_question_and_answer_are_html_escaped(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql("SELECT '<img src=x onerror=alert(1)>' AS v FROM dataset LIMIT 1")]
    provider.explanation = {"explanation": "<script>alert('x')</script>"}
    _ask(auth_client, dataset_id, "<b>bold?</b>")
    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text
    assert "<script>alert('x')</script>" not in page
    assert "<img src=x" not in page
    assert "<b>bold?</b>" not in page


def test_requires_login(client: TestClient) -> None:
    assert client.get("/datasets/1/analyze", follow_redirects=False).headers["location"] == "/login"
    assert client.post("/datasets/1/analyze", data={"question": "x"}, follow_redirects=False).headers["location"] == "/login"


def test_other_users_cannot_view_or_ask(auth_client: TestClient, make_client, provider: FakeProvider, app: FastAPI) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql("SELECT COUNT(*) AS n FROM dataset")]
    _ask(auth_client, dataset_id, "Alice's private question")

    bob = make_client("bob@example.com")
    assert bob.get(f"/datasets/{dataset_id}/analyze").status_code == 404
    assert _ask(bob, dataset_id, "steal data").status_code == 404
    assert len(provider.calls) == 2  # only Alice's question reached the AI (SQL + explanation)

    # Bob's own dataset shows none of Alice's history.
    bob_dataset = dataset_id_from(upload(bob, "mine.csv", SALES_CSV))
    assert "Alice&#39;s private question" not in bob.get(f"/datasets/{bob_dataset}/analyze").text

    with app.state.databases.session_factory() as db:
        assert db.query(AnalysisHistory).count() == 1


def test_users_dataset_is_isolated_from_other_datasets(auth_client: TestClient, make_client, provider: FakeProvider) -> None:
    """Even if the AI names another user's real table, the query is refused."""
    alice_ds = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    bob = make_client("bob@example.com")
    bob_ds = dataset_id_from(upload(bob, "secret.csv", b"secret\nbob-only-value\n"))

    from app.models import Dataset

    with bob.app.state.databases.session_factory() as db:  # type: ignore[attr-defined]
        bob_table = db.get(Dataset, bob_ds).table_name

    provider.sql_replies = lambda _m: sql(f'SELECT * FROM "{bob_table}"')
    _ask(auth_client, alice_ds, "show everything")
    page = auth_client.get(f"/datasets/{alice_ds}/analyze").text
    assert "bob-only-value" not in page
    assert "query failed" in page
