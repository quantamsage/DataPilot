"""Credentials and raw evaluation outputs stay out of git; evaluation tests stay offline."""

import shutil
import socket
import subprocess
from pathlib import Path

import anthropic
import pytest

from tests.evals.conftest import NetworkAccessError

REPO = Path(__file__).resolve().parents[2]


def _ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path], cwd=REPO, capture_output=True, check=False
    )
    assert result.returncode in (0, 1), result.stderr
    return result.returncode == 0


needs_git = pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="git not available")


@needs_git
@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "evals/.env",
        "evals/.env.local",
        "evals/results/run-1/items.jsonl",
        "evals/results/run-1/manifest.json",
        "evals/tmp/datasets.db",
        "evals/tmp/scratch.sqlite",
        ".coverage",
    ],
)
def test_secrets_and_run_outputs_are_ignored(path: str) -> None:
    assert _ignored(path), path


@needs_git
@pytest.mark.parametrize(
    "path",
    [".env.example", "evals/env.example", "evals/BUDGET.md", "evals/benchmark/holdout.lock", "evals/runner.py"],
)
def test_templates_and_harness_files_are_tracked(path: str) -> None:
    assert not _ignored(path), path


def test_key_template_contains_no_key() -> None:
    template = (REPO / "evals" / "env.example").read_text(encoding="utf-8")
    assignments = [line for line in template.splitlines() if line and not line.startswith("#")]
    assert assignments == ["ANTHROPIC_API_KEY="]


def test_network_is_blocked_in_evaluation_tests() -> None:
    with pytest.raises(NetworkAccessError):
        socket.create_connection(("api.anthropic.com", 443), timeout=1)


def test_a_real_client_cannot_reach_the_api_from_evaluation_tests() -> None:
    """Even a real SDK client with a (fake) key fails before any byte leaves the machine."""
    client = anthropic.Anthropic(api_key="sk-ant-not-a-real-key", max_retries=0)
    with pytest.raises((NetworkAccessError, anthropic.APIConnectionError)) as info:
        client.models.list()
    # The failure must come from the guard, not from a real (offline) network error.
    chain: list[BaseException] = []
    error: BaseException | None = info.value
    while error is not None and len(chain) < 10:
        chain.append(error)
        error = error.__cause__ or error.__context__
    assert any(isinstance(e, NetworkAccessError) for e in chain), chain
