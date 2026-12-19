"""Git provenance in run manifests: untracked files, content fingerprint, compatibility.

Every test that needs a repository builds a throwaway one in tmp_path; none touches
this repository's working tree.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from evals import run as cli
from evals.manifest import build_manifest, content_fingerprint, git_state
from evals.workspace import evaluation_settings

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", f"core.hooksPath={repo / '.no-hooks'}", "-c", "user.name=Test",
                    "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                   cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "evals").mkdir()
    (root / "app" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (root / "evals" / "runner.py").write_text("X = 1\n", encoding="utf-8")
    (root / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (root / "README.md").write_text("readme\n", encoding="utf-8")
    (root / ".gitignore").write_text("evals/results/\n__pycache__/\nevals/.env\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def test_clean_repository(repo: Path) -> None:
    state = git_state(repo)
    assert len(state["commit"]) == 40
    assert state["dirty"] is False
    assert state["untracked"] == []
    assert state["dirty_including_untracked"] is False


def test_untracked_file_is_reported_without_changing_dirty(repo: Path) -> None:
    (repo / "evals" / "local.py").write_text("new = True\n", encoding="utf-8")
    state = git_state(repo)
    # ``dirty`` keeps its original meaning: the paid-run gate depends on it.
    assert state["dirty"] is False
    assert state["untracked"] == ["evals/local.py"]
    assert state["dirty_including_untracked"] is True


def test_modified_tracked_file(repo: Path) -> None:
    (repo / "app" / "main.py").write_text("print('changed')\n", encoding="utf-8")
    state = git_state(repo)
    assert state["dirty"] is True
    assert state["dirty_including_untracked"] is True
    assert state["untracked"] == []


def test_ignored_files_do_not_make_the_tree_dirty(repo: Path) -> None:
    (repo / "evals" / "results" / "run1").mkdir(parents=True)
    (repo / "evals" / "results" / "run1" / "items.jsonl").write_text("{}\n", encoding="utf-8")
    (repo / "evals" / ".env").write_text("SECRET=never-read\n", encoding="utf-8")
    state = git_state(repo)
    assert state["dirty_including_untracked"] is False
    assert state["untracked"] == []


def test_git_unavailable_is_unknown_not_clean(tmp_path: Path) -> None:
    state = git_state(tmp_path)  # not a repository: git fails
    assert state["commit"] is None
    assert state["dirty"] is None
    assert state["untracked"] is None
    assert state["dirty_including_untracked"] is None


def test_content_fingerprint_detects_edits_additions_and_deletions(repo: Path) -> None:
    base = content_fingerprint(repo)
    assert base is not None and base["files"] == 3  # app/main.py, evals/runner.py, requirements.txt
    (repo / "app" / "main.py").write_text("print('edited')\n", encoding="utf-8")
    edited = content_fingerprint(repo)
    assert edited["sha256"] != base["sha256"]
    (repo / "evals" / "extra.py").write_text("added = 1\n", encoding="utf-8")
    added = content_fingerprint(repo)
    assert added["sha256"] != edited["sha256"] and added["files"] == 4
    (repo / "evals" / "extra.py").unlink()
    (repo / "evals" / "runner.py").unlink()  # a tracked file deleted
    deleted = content_fingerprint(repo)
    assert deleted["sha256"] not in (base["sha256"], edited["sha256"], added["sha256"])


def test_content_fingerprint_ignores_run_outputs_and_out_of_scope_files(repo: Path) -> None:
    base = content_fingerprint(repo)
    (repo / "evals" / "results" / "r").mkdir(parents=True)
    (repo / "evals" / "results" / "r" / "manifest.json").write_text("{}", encoding="utf-8")
    (repo / "evals" / ".env").write_text("SECRET=never-read\n", encoding="utf-8")
    (repo / "README.md").write_text("docs change outside the scope\n", encoding="utf-8")
    (repo / "notes.txt").write_text("untracked, outside the scope\n", encoding="utf-8")
    assert content_fingerprint(repo) == base


def test_content_fingerprint_never_reads_an_env_file_even_if_not_ignored(repo: Path) -> None:
    (repo / ".gitignore").write_text("evals/results/\n", encoding="utf-8")  # .env no longer ignored
    base = content_fingerprint(repo)
    (repo / "evals" / ".env").write_text("SECRET=never-read\n", encoding="utf-8")
    assert content_fingerprint(repo) == base


def test_live_manifest_keeps_every_existing_git_key(tmp_path: Path) -> None:
    manifest = build_manifest(run_id="r", mode="live", settings_by_model={"m": evaluation_settings(tmp_path)},
                              item_ids=["core-001"], split="dev", repetitions=1, pricing=None, budget=None)
    assert {"commit", "dirty"} <= set(manifest["git"])
    assert {"untracked", "dirty_including_untracked"} <= set(manifest["git"])


def test_paid_run_git_gate_is_unchanged_by_untracked_files(tmp_path: Path, capsys, monkeypatch) -> None:
    """Decision C5: the paid path still checks tracked changes only.

    A tree whose only change is an untracked file passes the paid-run git gate
    exactly as before; the run then stops at the typed confirmation, so nothing is sent.
    """
    from tests.evals.test_runner import FAKE_KEY, PRICING, _approved, _never

    env_file = tmp_path / "evals.env"
    env_file.write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    _approved(tmp_path, monkeypatch, env_file)
    monkeypatch.setattr(cli, "git_state", lambda: {"commit": "a" * 40, "dirty": False, "untracked": ["x.py"],
                                                   "dirty_including_untracked": True})
    code = cli.main(["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "TEST-1", "--cap", "5",
                     "--results-dir", str(tmp_path)], client_factory=_never, confirm=lambda p: "yes",
                    today=PRICING.verified_on)
    out = capsys.readouterr()
    assert "clean, committed working tree" not in out.err
    assert code == 1 and "nothing was sent" in out.out


def test_run_outputs_are_excluded_even_if_not_git_ignored(repo: Path) -> None:
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")  # results and tmp not ignored
    base = content_fingerprint(repo)
    for folder in ("results/r", "tmp/r"):
        (repo / "evals" / folder).mkdir(parents=True)
        (repo / "evals" / folder / "items.jsonl").write_text("{}\n", encoding="utf-8")
    assert content_fingerprint(repo) == base
