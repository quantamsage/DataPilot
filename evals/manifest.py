"""The run manifest: everything needed to reproduce or audit a run (design §3.5).

Recorded: git commit and whether the tree had uncommitted changes, benchmark version
and fingerprints, dataset fingerprints, prompt fingerprint, models and parameters,
Python, SQLite and dependency versions, platform, date, prices used, budget and
run configuration. Never recorded: API keys or any other secret.
"""

import hashlib
import json
import platform
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services import analysis_pipeline
from evals import benchmark, datasets
from evals.pricing import Pricing
from evals.recorder import EVALUATION_MAX_RETRIES

REPO = Path(__file__).resolve().parents[1]
# Settings copied into the manifest. Deliberately an allow-list: nothing secret is in it.
RECORDED_SETTINGS = (
    "anthropic_model", "ai_max_tokens", "ai_effort", "ai_timeout_seconds", "ai_server_fallback",
    "ai_max_corrections", "ai_explanation_rows", "query_max_rows", "query_timeout_seconds",
)


def _git(*args: str, repo: Path = REPO) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state(repo: Path = REPO) -> dict[str, Any]:
    """Commit and working-tree state.

    ``dirty`` keeps its original meaning (tracked changes only); the paid-run gate in
    ``evals.run`` relies on it and is unchanged. ``untracked`` and
    ``dirty_including_untracked`` are additive: they also count files git does not
    track yet (ignored files, such as run outputs, are not counted). Local official
    runs require ``dirty_including_untracked`` to be false.
    """
    status = _git("status", "--porcelain", "--untracked-files=no", repo=repo)
    full = _git("status", "--porcelain=v1", "-z", "--untracked-files=all", repo=repo)
    entries = [] if full is None else [e for e in full.split("\0") if e]
    untracked = None if full is None else sorted(e[3:] for e in entries if e.startswith("?? "))
    return {
        "commit": _git("rev-parse", "HEAD", repo=repo),
        "dirty": None if status is None else bool(status),
        "untracked": untracked,
        "dirty_including_untracked": None if full is None else bool(entries),
    }


# Repository content that determines how a run behaves. Paths are repo-relative.
# Ignored files (run outputs under evals/results/, caches, evals/.env, databases) are
# never listed by ``git ls-files --exclude-standard`` and so never hashed or read.
CONTENT_SCOPE = ("app", "evals", "requirements.txt")
CONTENT_EXCLUDED_PREFIXES = ("evals/results/", "evals/tmp/")


def content_fingerprint(repo: Path = REPO, scope: tuple[str, ...] = CONTENT_SCOPE) -> dict[str, Any] | None:
    """SHA-256 over the path and bytes of every tracked or untracked, non-ignored file in ``scope``.

    Detects edits, additions (untracked files included) and deletions. Runtime outputs
    (``CONTENT_EXCLUDED_PREFIXES`` and anything git ignores) are excluded, so a run's own
    result files never count as a change. Returns None if git is unavailable.
    """
    listing = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *scope, repo=repo)
    if listing is None:
        return None
    paths = sorted({p for p in listing.split("\0") if p and not p.startswith(CONTENT_EXCLUDED_PREFIXES)
                    and not Path(p).name.startswith(".env")})
    digest = hashlib.sha256()
    for path in paths:
        file = repo / path
        content = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else "missing"
        digest.update(f"{path}\0{content}\n".encode())
    return {"sha256": digest.hexdigest(), "files": len(paths), "scope": list(scope)}


def prompt_fingerprint() -> str:
    """SHA-256 of the system prompts and response schemas DataPilot sends."""
    payload = {
        "sql_system": analysis_pipeline.SQL_SYSTEM_PROMPT,
        "explanation_system": analysis_pipeline.EXPLANATION_SYSTEM_PROMPT,
        "sql_schema": analysis_pipeline.SQL_RESPONSE_SCHEMA,
        "explanation_schema": analysis_pipeline.EXPLANATION_RESPONSE_SCHEMA,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        name = line.split("#")[0].strip().split("==")[0].split("[")[0].strip()
        if not name:
            continue
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(
    *,
    run_id: str,
    mode: str,
    settings_by_model: dict[str, Settings],
    item_ids: list[str],
    split: str,
    repetitions: int,
    pricing: Pricing | None,
    budget: dict[str, Any] | None,
    operator_notes: str = "",
    operator: str = "",
    started_at_utc: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return {
        "run_id": run_id,
        "mode": mode,
        "operator": operator,
        "started_at_utc": started_at_utc or now,
        "finished_at_utc": now,
        "git": git_state(),
        "benchmark": {
            "version": benchmark.version(),
            "sha256": benchmark.benchmark_sha256(),
            "split": split,
            "item_ids": item_ids,
            "repetitions": repetitions,
        },
        "datasets": {key: ds.fingerprint() for key, ds in sorted(datasets.DATASETS.items())},
        "known_ingestion_deviations": {
            key: list(ds.known_deviations) for key, ds in sorted(datasets.DATASETS.items()) if ds.known_deviations
        },
        "prompt_sha256": prompt_fingerprint(),
        "models": {
            model: {name: getattr(s, name) for name in RECORDED_SETTINGS} for model, s in settings_by_model.items()
        },
        "sdk_max_retries": EVALUATION_MAX_RETRIES if mode == "live" else None,
        "environment": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
            "dependencies": dependency_versions(),
        },
        "pricing": None if pricing is None else {
            "sha256": pricing.sha256,
            "verified_on": pricing.verified_on.isoformat(),
            "models": {m: {"input": str(r.input), "output": str(r.output)} for m, r in pricing.models.items()},
            "model_aliases": {k: list(v) for k, v in pricing.aliases.items()},
        },
        "budget": budget,
        "notes": operator_notes,
    }
