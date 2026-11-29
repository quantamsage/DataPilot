"""The demo datasets in samples/ upload cleanly and show the planted quality issues."""

from pathlib import Path

from sqlalchemy import select

from app.models import Dataset, DataProfile
from tests.conftest import CSRFClient

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _upload(client: CSRFClient, name: str) -> int:
    response = client.post(
        "/datasets/upload", files={"file": (name, (SAMPLES / name).read_bytes(), "application/octet-stream")},
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text[:300]
    return int(response.headers["location"].rsplit("/", 1)[1])


def test_sales_sample(app, auth_client: CSRFClient) -> None:
    dataset_id = _upload(auth_client, "sales.csv")
    with app.state.databases.session_factory() as db:
        dataset = db.get(Dataset, dataset_id)
        types = {c.column_name: c.detected_type for c in dataset.columns}
        profile = db.scalar(select(DataProfile).where(DataProfile.dataset_id == dataset_id))
    assert dataset.row_count == 241
    assert types["order_date"] == "datetime"
    assert types["units_sold"] == "integer" and types["revenue"] == "float"

    issues = {(i["issue_type"], tuple(i["columns"])) for i in profile.profile_data["issues"]}
    kinds = {kind for kind, _ in issues}
    assert {"missing_values", "duplicate_rows", "outliers", "whitespace"} <= kinds
    assert ("outliers", ("units_sold",)) in issues
    assert "Data quality" in auth_client.get(f"/datasets/{dataset_id}/quality").text


def test_employees_sample(app, auth_client: CSRFClient) -> None:
    dataset_id = _upload(auth_client, "employees.xlsx")
    with app.state.databases.session_factory() as db:
        dataset = db.get(Dataset, dataset_id)
        types = {c.column_name: c.detected_type for c in dataset.columns}
    assert dataset.row_count == 60
    assert types == {
        "employee_id": "text",
        "name": "text",
        "department": "text",
        "salary": "integer",
        "start_date": "datetime",
        "remote": "boolean",
    }
