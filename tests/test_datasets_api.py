import re

from fastapi.testclient import TestClient

from app.services import dataset_storage
from tests.helpers import SALES_CSV, SALES_XLSX_ROWS, make_csv, make_xlsx


def upload(client: TestClient, filename: str, content: bytes, name: str = ""):
    return client.post(
        "/datasets/upload",
        files={"file": (filename, content, "application/octet-stream")},
        data={"name": name},
        follow_redirects=False,
    )


def dataset_id_from(response) -> int:
    match = re.fullmatch(r"/datasets/(\d+)", response.headers["location"])
    assert match, response.headers.get("location")
    return int(match.group(1))


# ------------------------------------------------------------------ upload


def test_upload_csv_and_view(auth_client: TestClient) -> None:
    response = upload(auth_client, "sales.csv", SALES_CSV)
    assert response.status_code == 303
    dataset_id = dataset_id_from(response)

    page = auth_client.get(f"/datasets/{dataset_id}")
    assert page.status_code == 200
    assert "sales.csv" in page.text
    assert "units_sold" in page.text and "Units Sold" in page.text
    assert "Widget" in page.text
    assert "5 rows" in page.text  # flash message


def test_upload_excel(auth_client: TestClient) -> None:
    response = upload(auth_client, "staff.xlsx", make_xlsx(SALES_XLSX_ROWS), name="Staff list")
    dataset_id = dataset_id_from(response)
    page = auth_client.get(f"/datasets/{dataset_id}")
    assert "Staff list" in page.text
    assert "2021-03-01" in page.text
    assert "badge-datetime" in page.text


def test_upload_rejects_unsupported_type(auth_client: TestClient) -> None:
    response = upload(auth_client, "notes.txt", b"hello")
    assert response.status_code == 400
    assert "Unsupported file type" in response.text


def test_upload_rejects_empty_file(auth_client: TestClient) -> None:
    response = upload(auth_client, "empty.csv", b"")
    assert response.status_code == 400
    assert "empty" in response.text


def test_upload_rejects_oversized_file(auth_client: TestClient) -> None:
    big = make_csv(1) + b"x" * (1024 * 1024 + 10)  # settings fixture limit is 1 MB
    response = upload(auth_client, "big.csv", big)
    assert response.status_code == 400
    assert "1 MB limit" in response.text


def test_upload_requires_login(client: TestClient) -> None:
    response = upload(client, "sales.csv", SALES_CSV)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


# ------------------------------------------------------------------ listing & dashboard


def test_dashboard_and_list_show_datasets(auth_client: TestClient) -> None:
    empty = auth_client.get("/")
    assert "haven't uploaded any datasets" in empty.text

    upload(auth_client, "sales.csv", SALES_CSV, name="Q1 Sales")
    upload(auth_client, "more.csv", make_csv(12))

    dashboard = auth_client.get("/")
    assert "Q1 Sales" in dashboard.text and "more" in dashboard.text
    assert ">17<" in dashboard.text  # total records 5 + 12

    listing = auth_client.get("/datasets")
    assert "2 datasets" in listing.text
    assert listing.text.index("more") < listing.text.index("Q1 Sales")  # newest first


# ------------------------------------------------------------------ preview


def test_preview_pagination(auth_client: TestClient) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "nums.csv", make_csv(25)))  # page size is 10

    page2 = auth_client.get(f"/datasets/{dataset_id}?page=2")
    assert "Rows 11–20 of 25" in page2.text
    assert "Page 2 of 3" in page2.text

    beyond = auth_client.get(f"/datasets/{dataset_id}?page=50")
    assert "Page 3 of 3" in beyond.text

    invalid = auth_client.get(f"/datasets/{dataset_id}?page=abc")
    assert invalid.status_code == 400


def test_preview_escapes_html_in_values(auth_client: TestClient) -> None:
    content = b"name,note\n<script>alert(1)</script>,ok\n"
    dataset_id = dataset_id_from(upload(auth_client, "xss.csv", content))
    page = auth_client.get(f"/datasets/{dataset_id}")
    assert "<script>alert(1)</script>" not in page.text
    assert "&lt;script&gt;" in page.text


# ------------------------------------------------------------------ deletion


def test_delete_dataset(auth_client: TestClient, app) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    with app.state.databases.session_factory() as db:
        from app.models import Dataset

        table_name = db.get(Dataset, dataset_id).table_name

    response = auth_client.post(f"/datasets/{dataset_id}/delete", follow_redirects=False)
    assert response.status_code == 303
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 404
    assert not dataset_storage.table_exists(app.state.databases.datasets_engine, table_name)


def test_delete_requires_post(auth_client: TestClient) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    assert auth_client.get(f"/datasets/{dataset_id}/delete").status_code in (404, 405)
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 200


# ------------------------------------------------------------------ isolation between users


def test_users_cannot_see_or_delete_each_others_datasets(auth_client: TestClient, make_client) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV, name="Alice private"))

    bob = make_client("bob@example.com")
    assert "Alice private" not in bob.get("/").text
    assert "Alice private" not in bob.get("/datasets").text
    assert bob.get(f"/datasets/{dataset_id}").status_code == 404
    assert bob.get(f"/datasets/{dataset_id}?page=2").status_code == 404
    assert bob.post(f"/datasets/{dataset_id}/delete").status_code == 404

    # Alice still has her dataset.
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 200


def test_unknown_dataset_is_404(auth_client: TestClient) -> None:
    assert auth_client.get("/datasets/9999").status_code == 404
