"""Shared pytest fixtures: every test gets fresh temporary databases."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

TEST_PASSWORD = "correct-horse-battery"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        secret_key="test-secret",
        app_database_path=tmp_path / "app.db",
        datasets_database_path=tmp_path / "datasets.db",
        max_upload_size_mb=1,
        preview_page_size=10,
        # Never pick up a real key from the environment or .env in tests.
        anthropic_api_key="",
    )


@pytest.fixture
def app(settings: Settings) -> Iterator[FastAPI]:
    application = create_app(settings)
    yield application
    application.state.databases.dispose()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def register(client: TestClient, email: str, password: str = TEST_PASSWORD):
    return client.post(
        "/register",
        data={"email": email, "password": password, "confirm_password": password},
        follow_redirects=False,
    )


@pytest.fixture
def auth_client(client: TestClient) -> TestClient:
    """A client logged in as alice@example.com."""
    response = register(client, "alice@example.com")
    assert response.status_code == 303
    return client


@pytest.fixture
def make_client(app: FastAPI) -> Iterator:
    """Factory for additional independent (separately logged-in) clients."""
    clients: list[TestClient] = []

    def _make(email: str) -> TestClient:
        c = TestClient(app)
        clients.append(c)
        assert register(c, email).status_code == 303
        return c

    yield _make
    for c in clients:
        c.close()
