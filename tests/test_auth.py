from fastapi.testclient import TestClient
from sqlalchemy import select

from app.models import User
from tests.conftest import TEST_PASSWORD, register


def test_register_creates_user_and_logs_in(client: TestClient) -> None:
    response = register(client, "Alice@Example.com")
    assert response.status_code == 303
    assert response.headers["location"] == "/"

    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "alice@example.com" in dashboard.text  # email is normalized


def test_password_is_hashed(client: TestClient, app) -> None:
    register(client, "bob@example.com")
    with app.state.databases.session_factory() as db:
        user = db.scalar(select(User).where(User.email == "bob@example.com"))
    assert user is not None
    assert user.password_hash != TEST_PASSWORD
    assert user.password_hash.startswith("$2")


def test_register_rejects_duplicate_email(client: TestClient) -> None:
    register(client, "alice@example.com")
    client.post("/logout")
    response = register(client, "ALICE@example.com")
    assert response.status_code == 400
    assert "already exists" in response.text


def test_register_validates_input(client: TestClient) -> None:
    response = client.post(
        "/register",
        data={"email": "not-an-email", "password": "short", "confirm_password": "short"},
    )
    assert response.status_code == 400
    assert "Email" in response.text
    assert "Password" in response.text


def test_register_rejects_mismatched_passwords(client: TestClient) -> None:
    response = client.post(
        "/register",
        data={"email": "a@example.com", "password": "password-one", "confirm_password": "password-two"},
    )
    assert response.status_code == 400
    assert "Passwords do not match" in response.text


def test_login_and_logout(client: TestClient) -> None:
    register(client, "alice@example.com")
    client.post("/logout")
    assert client.get("/", follow_redirects=False).headers["location"] == "/login"

    response = client.post(
        "/login", data={"email": "alice@example.com", "password": TEST_PASSWORD}, follow_redirects=False
    )
    assert response.status_code == 303
    assert client.get("/").status_code == 200


def test_login_rejects_wrong_password(client: TestClient) -> None:
    register(client, "alice@example.com")
    client.post("/logout")
    response = client.post("/login", data={"email": "alice@example.com", "password": "wrong-password"})
    assert response.status_code == 400
    assert "Invalid email or password" in response.text


def test_login_rejects_unknown_user(client: TestClient) -> None:
    response = client.post("/login", data={"email": "nobody@example.com", "password": "whatever-123"})
    assert response.status_code == 400
    assert "Invalid email or password" in response.text


def test_protected_pages_redirect_to_login(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_tampered_session_cookie_is_rejected(client: TestClient) -> None:
    register(client, "alice@example.com")
    client.cookies.clear()
    client.cookies.set("datapilot_session", "forged-value")
    response = client.get("/", follow_redirects=False)
    assert response.headers["location"] == "/login"
