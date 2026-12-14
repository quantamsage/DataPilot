"""Session revocation, expiry, fixation, secret-key handling and login throttling."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from app.config import Settings
from app.main import create_app
from app.models import User, UserSession
from app.services import auth_service
from app.services.rate_limit import LoginThrottle, SlidingWindowLimiter
from tests.conftest import TEST_PASSWORD, CSRFClient, register


def _login(client: CSRFClient, email: str, password: str = TEST_PASSWORD):
    return client.post("/login", data={"email": email, "password": password}, follow_redirects=False)


def _logout(client: CSRFClient) -> None:
    client.post("/logout", follow_redirects=False)


# ------------------------------------------------------------------ sessions


def test_logout_revokes_a_copied_session_cookie(app, auth_client: CSRFClient) -> None:
    stolen = auth_client.cookies.get("datapilot_session")
    _logout(auth_client)

    with CSRFClient(app) as attacker:
        attacker.cookies.set("datapilot_session", stolen)
        response = attacker.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_session_row_stores_only_a_hash(app, auth_client: CSRFClient) -> None:
    with app.state.databases.session_factory() as db:
        rows = db.scalars(select(UserSession)).all()
    assert len(rows) == 1
    assert len(rows[0].token_hash) == 64
    assert rows[0].token_hash not in auth_client.cookies.get("datapilot_session", "")


def test_expired_session_is_rejected(auth_client: CSRFClient, monkeypatch: pytest.MonkeyPatch) -> None:
    later = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=13)  # default TTL is 12h
    monkeypatch.setattr(auth_service, "_naive_utcnow", lambda: later)
    response = auth_client.get("/", follow_redirects=False)
    assert response.headers["location"] == "/login"


def test_login_replaces_previous_session(app, client: CSRFClient) -> None:
    register(client, "alice@example.com")
    first = client.cookies.get("datapilot_session")
    _login(client, "alice@example.com")
    with app.state.databases.session_factory() as db:
        assert db.query(UserSession).count() == 1  # the earlier session row was revoked

    with CSRFClient(app) as other:
        other.cookies.set("datapilot_session", first)
        assert other.get("/", follow_redirects=False).status_code == 303


def test_deleted_user_session_is_dropped(app, auth_client: CSRFClient) -> None:
    with app.state.databases.session_factory() as db:
        db.delete(db.scalar(select(User)))
        db.commit()
    assert auth_client.get("/", follow_redirects=False).headers["location"] == "/login"


def test_session_token_only_valid_for_its_own_user(app, auth_client: CSRFClient, make_client) -> None:
    make_client("bob@example.com")
    with app.state.databases.session_factory() as db:
        alice = db.scalar(select(User).where(User.email == "alice@example.com"))
        bob = db.scalar(select(User).where(User.email == "bob@example.com"))
        token = auth_service.create_session(db, alice, timedelta(hours=1))
        assert auth_service.get_session_user(db, alice.id, token).id == alice.id
        assert auth_service.get_session_user(db, bob.id, token) is None


def test_missing_secret_key_uses_random_key(tmp_path: Path) -> None:
    def make(sub: str) -> Settings:
        return Settings(
            _env_file=None,
            secret_key="",
            app_database_path=tmp_path / sub / "app.db",
            datasets_database_path=tmp_path / sub / "datasets.db",
            anthropic_api_key="",
        )

    app_a, app_b = create_app(make("a")), create_app(make("b"))
    with CSRFClient(app_a) as a:
        assert register(a, "alice@example.com").status_code == 303
        cookie = a.cookies.get("datapilot_session")
        assert a.get("/").status_code == 200
    # A cookie signed by one instance's random key is worthless to another.
    with CSRFClient(app_b) as b:
        b.cookies.set("datapilot_session", cookie)
        assert b.get("/", follow_redirects=False).status_code == 303
    for application in (app_a, app_b):
        application.state.databases.dispose()


def test_session_cookie_has_max_age(client: CSRFClient) -> None:
    response = register(client, "alice@example.com")
    cookie_header = response.headers["set-cookie"].lower()
    assert "max-age=43200" in cookie_header
    assert "httponly" in cookie_header and "samesite=lax" in cookie_header


# ------------------------------------------------------------------ throttling


def test_login_is_throttled_per_account(client: CSRFClient) -> None:
    register(client, "alice@example.com")
    _logout(client)
    for _ in range(5):
        assert _login(client, "alice@example.com", "wrong-password").status_code == 400
    blocked = _login(client, "Alice@Example.com", TEST_PASSWORD)  # correct password, still blocked
    assert blocked.status_code == 429
    assert "Too many failed login attempts" in blocked.text


def test_login_throttle_window_expires() -> None:
    now = [0.0]
    throttle = LoginThrottle(2, 100, 60, clock=lambda: now[0])
    throttle.record_failure("1.2.3.4", "a@example.com")
    throttle.record_failure("1.2.3.4", "a@example.com")
    assert throttle.retry_after("1.2.3.4", "a@example.com") == 60
    now[0] = 61
    assert throttle.retry_after("1.2.3.4", "a@example.com") is None


def test_login_throttled_per_address_across_accounts() -> None:
    throttle = LoginThrottle(100, 3, 60, clock=lambda: 0.0)
    for i in range(3):
        throttle.record_failure("1.2.3.4", f"user{i}@example.com")
    assert throttle.retry_after("1.2.3.4", "new@example.com") is not None
    assert throttle.retry_after("5.6.7.8", "new@example.com") is None


def test_successful_login_resets_account_counter(client: CSRFClient) -> None:
    register(client, "alice@example.com")
    _logout(client)
    for _ in range(4):
        _login(client, "alice@example.com", "wrong-password")
    assert _login(client, "alice@example.com").status_code == 303
    _logout(client)
    for _ in range(4):
        assert _login(client, "alice@example.com", "wrong-password").status_code == 400


def test_registration_is_rate_limited(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="s",
        app_database_path=tmp_path / "app.db",
        datasets_database_path=tmp_path / "datasets.db",
        anthropic_api_key="",
        registrations_per_address_per_hour=2,
    )
    application = create_app(settings)
    with CSRFClient(application) as c:
        for i in range(2):
            assert register(c, f"user{i}@example.com").status_code == 303
            _logout(c)
        response = register(c, "user9@example.com")
        assert response.status_code == 429
        assert "Too many accounts" in response.text
    application.state.databases.dispose()


def test_limiter_bounds_memory() -> None:
    limiter = SlidingWindowLimiter(1, 60, clock=lambda: 0.0)
    for i in range(10_050):
        limiter.hit(f"key-{i}")
    assert len(limiter._events) <= 10_001
