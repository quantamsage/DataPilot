"""Every evaluation test runs offline: any attempt to open a network connection fails the test.

This guards against an evaluation test accidentally reaching the real API (and
spending money). Tests that exercise the real SDK do so through a mock transport,
which never opens a socket.
"""

import socket
from collections.abc import Iterator

import pytest


class NetworkAccessError(AssertionError):
    """An evaluation test tried to open a network connection."""


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise NetworkAccessError("Evaluation tests must not open network connections.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


@pytest.fixture(autouse=True)
def _no_key_in_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A real key in the environment must never reach an evaluation test."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    yield
