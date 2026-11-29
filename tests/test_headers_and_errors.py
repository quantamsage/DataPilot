"""Security headers, CSP compatibility of templates, and safe error pages."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.services import dataset_service
from app.web import TEMPLATES_DIR
from tests.conftest import CSRFClient, register

STATIC_JS = Path(__file__).resolve().parent.parent / "app" / "static" / "js"


# ------------------------------------------------------------------ headers


@pytest.mark.parametrize("path", ["/login", "/register", "/static/css/style.css"])
def test_security_headers_on_every_response(client: CSRFClient, path: str) -> None:
    headers = client.get(path).headers
    csp = headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    assert "'unsafe-inline'" not in csp and "'unsafe-eval'" not in csp
    assert "frame-ancestors 'none'" in csp
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "same-origin"


def test_pages_are_not_cached_but_static_files_may_be(auth_client: CSRFClient) -> None:
    assert auth_client.get("/").headers["cache-control"] == "no-store"
    assert "no-store" not in auth_client.get("/static/css/style.css").headers.get("cache-control", "")


def test_error_and_redirect_responses_also_have_headers(client: CSRFClient) -> None:
    assert "content-security-policy" in client.get("/no/such/page").headers
    assert "content-security-policy" in client.get("/", follow_redirects=False).headers


# ------------------------------------------------------------------ CSP compatibility

_INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)(?![^>]*type=\"application/json\")[^>]*>", re.I)
_INLINE_HANDLER = re.compile(r"\son[a-z]+\s*=", re.I)
_STYLE_ATTR = re.compile(r"\sstyle\s*=", re.I)


@pytest.mark.parametrize("template", sorted(p.relative_to(TEMPLATES_DIR).as_posix() for p in TEMPLATES_DIR.rglob("*.html")))
def test_templates_contain_nothing_the_csp_would_block(template: str) -> None:
    text = (TEMPLATES_DIR / template).read_text(encoding="utf-8")
    assert not _INLINE_SCRIPT.search(text), "inline <script> (move it to a static file)"
    assert not _INLINE_HANDLER.search(text), "inline event handler (use a data attribute + app.js)"
    assert not _STYLE_ATTR.search(text), "style attribute (use a CSS class)"


def test_scripts_do_not_use_eval() -> None:
    for path in STATIC_JS.glob("*.js"):
        text = path.read_text(encoding="utf-8")
        assert "eval(" not in text and "new Function" not in text and "innerHTML" not in text, path.name


def test_shared_script_is_served(client: CSRFClient) -> None:
    page = client.get("/login").text
    assert "/static/js/app.js" in page
    assert client.get("/static/js/app.js").status_code == 200


# ------------------------------------------------------------------ errors


@pytest.fixture
def no_raise_client(app) -> TestClient:
    with CSRFClient(app, raise_server_exceptions=False) as c:
        yield c


def test_unexpected_error_shows_generic_page(no_raise_client: CSRFClient, monkeypatch: pytest.MonkeyPatch) -> None:
    register(no_raise_client, "alice@example.com")

    def boom(*_args, **_kwargs):
        raise RuntimeError('sqlite3.OperationalError: no such table "ds_0123abcd" at /srv/data/datasets.db')

    monkeypatch.setattr("app.routers.dashboard.list_datasets", boom)
    response = no_raise_client.get("/")
    assert response.status_code == 500
    assert "Something went wrong on our side" in response.text
    for leak in ("Traceback", "RuntimeError", "OperationalError", "ds_0123abcd", "/srv/data", "sqlite3"):
        assert leak not in response.text
    assert "content-security-policy" in response.headers


def test_unexpected_error_is_logged(no_raise_client: CSRFClient, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    register(no_raise_client, "alice@example.com")
    monkeypatch.setattr("app.routers.dashboard.list_datasets", lambda *a, **k: 1 / 0)
    no_raise_client.get("/")
    assert "Unhandled error on GET /" in caplog.text
    assert "ZeroDivisionError" in caplog.text


def test_failure_while_storing_upload_shows_generic_page(
    no_raise_client: CSRFClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(no_raise_client, "alice@example.com")

    def fail(*_args, **_kwargs):
        raise OSError("disk full writing ds_deadbeef")

    monkeypatch.setattr(dataset_service.dataset_storage, "create_table", fail)
    response = no_raise_client.post(
        "/datasets/upload", files={"file": ("a.csv", b"a,b\n1,2\n", "text/csv")}, follow_redirects=False
    )
    assert response.status_code == 500
    assert "ds_deadbeef" not in response.text and "disk full" not in response.text


@pytest.mark.parametrize(
    ("path", "status", "message"),
    [
        ("/no/such/page", 404, "could not be found"),
        ("/datasets/not-a-number", 400, "invalid parameters"),
        ("/datasets/999999", 404, "could not be found"),
        ("/logout", 405, "not available here"),
    ],
)
def test_http_errors_have_friendly_messages(auth_client: CSRFClient, path: str, status: int, message: str) -> None:
    response = auth_client.get(path)
    assert response.status_code == status
    assert message in response.text
    assert "detail" not in response.text.lower()


def test_validation_errors_do_not_echo_internals(auth_client: CSRFClient) -> None:
    upload = auth_client.post(
        "/datasets/upload", files={"file": ("a.csv", b"a,b\n1,2\n", "text/csv")}, follow_redirects=False
    )
    dataset_url = upload.headers["location"]
    response = auth_client.get(dataset_url + "?page=%27%3B--")
    assert response.status_code == 400
    assert "int_parsing" not in response.text and "pydantic" not in response.text.lower()


def test_error_page_keeps_navigation_for_logged_in_users(auth_client: CSRFClient) -> None:
    page = auth_client.get("/datasets/999999")
    assert page.status_code == 404
    assert "alice@example.com" in page.text and 'href="/datasets"' in page.text
