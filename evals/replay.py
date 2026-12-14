"""Replay: re-score a recorded run offline, with no API call (design §3.1).

Reads ``manifest.json`` and ``items.jsonl`` from a run folder, then:

1. checks the run was made with the current benchmark (version and SHA-256) and
   the current production prompts, and reports any difference instead of hiding it;
2. re-judges every answered or refused item from its stored result against the
   gold. A verdict that differs from the recorded one is an evaluator problem (the
   scorer or the gold changed since the run) and invalidates that item;
3. re-checks failed attempts, classifies every result and computes the metrics
   (``evals.scoring.score``).

Nothing is re-executed: no model call, no SQL query against the run's data.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.services.analysis_pipeline import AnalysisOutcome, Attempt
from evals import benchmark
from evals.benchmark import load_items
from evals.manifest import prompt_fingerprint
from evals.scoring.score import score_results
from evals.scoring.verdict import judge


class ReplayError(Exception):
    pass


@dataclass(frozen=True)
class StoredResult:
    """A recorded query result. Deliberately not the executor's QueryResult: the evals
    package never imports the executor module (design §3.10, checked by a test)."""

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool

    @property
    def row_count(self) -> int:
        return len(self.rows)


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path, items_path = run_dir / "manifest.json", run_dir / "items.jsonl"
    if not manifest_path.is_file() or not items_path.is_file():
        raise ReplayError(f"{run_dir} is not a run folder (needs manifest.json and items.jsonl)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for number, line in enumerate(items_path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ReplayError(f"items.jsonl line {number} is not valid JSON") from exc
    return manifest, results


def provenance_checks(manifest: dict[str, Any]) -> list[str]:
    """Differences between the run's recorded provenance and the current code."""
    notes = []
    recorded = manifest.get("benchmark", {})
    if recorded.get("version") != benchmark.version():
        notes.append(f"benchmark version was {recorded.get('version')}, now {benchmark.version()}")
    if recorded.get("sha256") != benchmark.benchmark_sha256():
        notes.append("benchmark item files changed since the run (SHA-256 differs)")
    if manifest.get("prompt_sha256") != prompt_fingerprint():
        notes.append("production prompts or response schemas changed since the run")
    if manifest.get("git", {}).get("dirty") is not False and manifest.get("mode") == "live":
        notes.append("the run's working tree was not recorded as clean")
    return notes


def _outcome(result: dict[str, Any]) -> AnalysisOutcome:
    rows = result.get("result_rows")
    query_result = None
    if rows is not None:
        query_result = StoredResult(columns=result.get("result_columns") or [], rows=rows,
                                   truncated=bool(result.get("result_truncated")))
    return AnalysisOutcome(
        status=result["status"], sql=result.get("sql"), result=query_result,
        explanation=result.get("explanation"),
        attempts=[Attempt(a.get("sql"), a.get("error", "")) for a in result.get("attempts", [])],
    )


def rejudge(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the results with ``replay_verdict`` and ``replay_problem`` added."""
    items = {i.id: i for i in load_items()}
    out = []
    for result in results:
        r = dict(result)
        item = items.get(r["item_id"])
        if item is None or r["status"] not in ("answered", "unanswerable", "failed"):
            r["replay_verdict"], r["replay_problem"] = r.get("verdict"), None
            out.append(r)
            continue
        stored = r.get("result_row_count")
        rows = r.get("result_rows")
        if r["status"] == "answered" and (rows is None or (stored is not None and len(rows) != stored)):
            r["replay_verdict"] = None
            r["replay_problem"] = "the stored result is incomplete, so the verdict cannot be re-derived"
            out.append(r)
            continue
        verdict = judge(item, _outcome(r)).verdict
        r["replay_verdict"] = verdict
        r["replay_problem"] = (None if verdict == r.get("verdict")
                               else f"recorded verdict {r.get('verdict')!r}, replay gives {verdict!r}")
        out.append(r)
    return out


def replay(run_dir: Path, work: Path) -> dict[str, Any]:
    manifest, results = load_run(run_dir)
    # Items whose verdict cannot be reproduced become evaluator exclusions in scoring.
    scored = score_results(rejudge(results), work, run_commit=manifest.get("git", {}).get("commit"))
    scored["manifest"] = manifest
    scored["provenance_notes"] = provenance_checks(manifest)
    return scored
