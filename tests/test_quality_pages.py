from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.models import DataProfile
from tests.helpers import SALES_CSV
from tests.test_datasets_api import dataset_id_from, upload

MESSY_CSV = (
    "id,region,amount,price\n"
    "1,North,10,5\n"
    "2,north,11,6\n"
    "3,South ,12,unknown\n"
    "4,South,10,7\n"
    "5,East,13,8\n"
    "6,East,11,9\n"
    "7,West,12,5\n"
    "8,West,10,6\n"
    "9,West,9000,7\n"
    "9,West,9000,7\n"
).encode("utf-8")


def test_overview_shows_profile_and_quality_summary(auth_client: TestClient) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    page = auth_client.get(f"/datasets/{dataset_id}")
    assert page.status_code == 200
    assert "Missing cells" in page.text and "Duplicate rows" in page.text
    assert "Numeric statistics" in page.text
    assert "Categorical values" in page.text
    assert "Data quality summary" in page.text
    assert "Missing values in “units_sold”" in page.text


def test_quality_page_lists_findings(auth_client: TestClient) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "messy.csv", MESSY_CSV))
    page = auth_client.get(f"/datasets/{dataset_id}/quality")
    assert page.status_code == 200
    text = page.text
    assert "Duplicate records" in text
    assert "Potential outliers in “amount”" in text
    assert "Mixed numbers and text in “price”" in text
    assert "Leading or trailing spaces in “region”" in text
    assert "Inconsistent capitalisation in “region”" in text
    assert "Recommendation:" in text
    assert "<code>unknown</code>" in text


def test_quality_page_for_clean_dataset(auth_client: TestClient) -> None:
    content = b"name,score\nann,3\nben,5\ncara,4\n"
    dataset_id = dataset_id_from(upload(auth_client, "clean.csv", content))
    page = auth_client.get(f"/datasets/{dataset_id}/quality")
    assert "No issues detected" in page.text


def test_quality_page_escapes_values(auth_client: TestClient) -> None:
    content = b"n\n1\n2\n3\n<script>alert(1)</script>\n"
    dataset_id = dataset_id_from(upload(auth_client, "xss.csv", content))
    page = auth_client.get(f"/datasets/{dataset_id}/quality")
    assert "<script>alert(1)</script>" not in page.text
    assert "&lt;script&gt;" in page.text


def test_profile_created_lazily_when_page_viewed(auth_client: TestClient, app: FastAPI) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    with app.state.databases.session_factory() as db:
        db.delete(db.scalar(select(DataProfile).where(DataProfile.dataset_id == dataset_id)))
        db.commit()

    page = auth_client.get(f"/datasets/{dataset_id}/quality")
    assert page.status_code == 200
    assert "Missing values in “units_sold”" in page.text
    with app.state.databases.session_factory() as db:
        assert db.scalar(select(DataProfile).where(DataProfile.dataset_id == dataset_id)) is not None


def test_profile_deleted_with_dataset(auth_client: TestClient, app: FastAPI) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    auth_client.post(f"/datasets/{dataset_id}/delete")
    with app.state.databases.session_factory() as db:
        assert db.scalar(select(DataProfile).where(DataProfile.dataset_id == dataset_id)) is None


def test_quality_page_isolated_between_users(auth_client: TestClient, make_client) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "messy.csv", MESSY_CSV))
    bob = make_client("bob@example.com")
    response = bob.get(f"/datasets/{dataset_id}/quality")
    assert response.status_code == 404
    assert "Duplicate records" not in response.text
    assert auth_client.get(f"/datasets/{dataset_id}/quality").status_code == 200


def test_quality_page_requires_login(client: TestClient) -> None:
    response = client.get("/datasets/1/quality", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/login"
