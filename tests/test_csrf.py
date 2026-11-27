"""CSRF protection: every state-changing request needs the session's token."""

import re

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TEST_PASSWORD, CSRFClient, register
from tests.helpers import SALES_CSV

_HIDDEN = re.compile(r'name="csrf_token" value="([^"]+)"')


def _upload(client: CSRFClient, **kwargs):
    return client.post(
        "/datasets/upload",
        files={"file": ("sales.csv", SALES_CSV, "text/csv")},
        data={"name": "s"},
        follow_redirects=False,
        **kwargs,
    )


def _dataset_id(client: CSRFClient) -> int:
    response = _upload(client)
    assert response.status_code == 303
    return int(response.headers["location"].rsplit("/", 1)[1])


def test_hidden_form_field_is_accepted(client: CSRFClient) -> None:
    """The path a real browser takes: the token travels in the form body."""
    token = _HIDDEN.search(client.get("/register").text).group(1)
    response = client.post(
        "/register",
        data={"email": "a@example.com", "password": TEST_PASSWORD, "confirm_password": TEST_PASSWORD, "csrf_token": token},
        csrf=False,
        follow_redirects=False,
    )
    assert response.status_code == 303


def test_multipart_form_field_is_accepted(auth_client: CSRFClient) -> None:
    token = _HIDDEN.search(auth_client.get("/datasets/upload").text).group(1)
    response = auth_client.post(
        "/datasets/upload",
        files={"file": ("sales.csv", SALES_CSV, "text/csv")},
        data={"csrf_token": token},
        csrf=False,
        follow_redirects=False,
    )
    assert response.status_code == 303


@pytest.mark.parametrize("path", ["/login", "/register"])
def test_anonymous_forms_require_token(client: CSRFClient, path: str) -> None:
    client.get(path)
    response = client.post(path, data={"email": "a@example.com", "password": "x" * 10}, csrf=False)
    assert response.status_code == 403
    assert "expired" in response.text


def test_every_authenticated_post_requires_token(auth_client: CSRFClient) -> None:
    dataset_id = _dataset_id(auth_client)
    for path in ["/logout", "/datasets/upload", f"/datasets/{dataset_id}/delete", f"/datasets/{dataset_id}/analyze"]:
        response = auth_client.post(path, data={"question": "q"}, csrf=False, follow_redirects=False)
        assert response.status_code == 403, path
    # Nothing happened: still logged in, dataset still there.
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 200


def test_wrong_token_rejected(auth_client: CSRFClient) -> None:
    dataset_id = _dataset_id(auth_client)
    response = auth_client.post(f"/datasets/{dataset_id}/delete", csrf="forged-token")
    assert response.status_code == 403
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 200


def test_token_from_another_session_rejected(app, auth_client: CSRFClient) -> None:
    dataset_id = _dataset_id(auth_client)
    with CSRFClient(app) as other:
        foreign = other.csrf_token()
    response = auth_client.post(f"/datasets/{dataset_id}/delete", csrf=foreign)
    assert response.status_code == 403


def test_cross_origin_request_rejected_even_with_token(auth_client: CSRFClient) -> None:
    dataset_id = _dataset_id(auth_client)
    for header, value in [("Origin", "https://evil.example"), ("Referer", "https://evil.example/page"), ("Origin", "null")]:
        response = auth_client.post(f"/datasets/{dataset_id}/delete", headers={header: value})
        assert response.status_code == 403, (header, value)
    assert auth_client.get(f"/datasets/{dataset_id}").status_code == 200


def test_same_origin_header_allowed(auth_client: CSRFClient) -> None:
    dataset_id = _dataset_id(auth_client)
    response = auth_client.post(
        f"/datasets/{dataset_id}/delete", headers={"Origin": "http://testserver"}, follow_redirects=False
    )
    assert response.status_code == 303


def test_token_rotates_at_login(client: CSRFClient) -> None:
    before = client.csrf_token()
    register(client, "a@example.com")
    after = client.csrf_token()
    assert before != after
    # The pre-login token no longer works.
    assert client.post("/logout", csrf=before).status_code == 403


def test_plain_testclient_without_token_is_rejected(app) -> None:
    with TestClient(app) as raw:
        raw.get("/register")
        response = raw.post(
            "/register", data={"email": "a@example.com", "password": TEST_PASSWORD, "confirm_password": TEST_PASSWORD}
        )
        assert response.status_code == 403
