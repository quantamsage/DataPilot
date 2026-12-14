"""Run benchmark items through the real DataPilot pipeline (design §3.1, §3.4).

Every question goes through ``run_analysis`` with the context ``ask_question`` would
build (see ``evals.workspace``), so the validator, the column restrictions, the
read-only executor and the correction loop are the production ones. There is no
evaluation-only bypass.

Modes:
  offline  ScriptedProvider replays each item's reference (or negative) reply. No
           network, no key, no cost. Used for self-tests and report fixtures.
  live     The production ``AnthropicProvider`` with a ``RecordingClient``: real,
           paid calls under the budget guard. Only ``evals.run`` starts this, and only
           with an APPROVED entry in ``evals/BUDGET.md``.

Correction probes: the first SQL reply is the item's seeded reply, supplied locally
(no API call); later replies come from the model, which sees the real rejection.
"""

import json
import os
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services.ai_provider import AIProvider, AnthropicProvider
from app.services.analysis_pipeline import (
    SQL_RESPONSE_SCHEMA,
    AnalysisOutcome,
    run_analysis,
)
from evals.benchmark import CATEGORIES, Item, assign_splits, load_items
from evals.budget import Budget, BudgetExceeded
from evals.pricing import Pricing
from evals.recorder import CallRecord, RecordingClient, is_infrastructure_failure
from evals.scoring.verdict import judge
from evals.scripted import ScriptedProvider, canned_replies, sql_reply
from evals.workspace import UploadFailed, Workspace, evaluation_settings

EVALS_DIR = Path(__file__).resolve().parent
EVALS_ENV = EVALS_DIR / ".env"
RESULTS_DIR = EVALS_DIR / "results"
# Settings a run must keep at their production defaults (design §3.9, decision D2).
PRODUCTION_SETTINGS = (
    "ai_max_tokens", "ai_effort", "ai_timeout_seconds", "ai_max_corrections",
    "ai_explanation_rows", "query_max_rows", "query_timeout_seconds",
)


class RunError(Exception):
    """The run cannot start safely (configuration, credentials, selection)."""


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


# --------------------------------------------------------------------------- selection


def select_items(items: list[Item], split: str, limit: int | None = None, ids: list[str] | None = None) -> list[Item]:
    """Items of ``split`` in a stable, category-balanced order (round-robin over categories)."""
    if split not in ("dev", "holdout"):
        raise RunError(f"unknown split {split!r}")
    splits = assign_splits(items)
    chosen = [i for i in items if splits[i.id] == split]
    if ids:
        by_id = {i.id: i for i in chosen}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise RunError(f"not in the {split} split: {missing}")
        return [by_id[i] for i in ids]
    queues = {c: sorted((i for i in chosen if i.category == c), key=lambda i: i.id) for c in CATEGORIES}
    ordered: list[Item] = []
    while any(queues.values()):
        for category in CATEGORIES:
            if queues[category]:
                ordered.append(queues[category].pop(0))
    return ordered[:limit] if limit is not None else ordered


# --------------------------------------------------------------------------- settings


def _production_default(name: str) -> Any:
    return Settings.model_fields[name].default


def check_production_settings(settings: Settings) -> None:
    changed = {n: getattr(settings, n) for n in PRODUCTION_SETTINGS if getattr(settings, n) != _production_default(n)}
    if changed:
        raise RunError(f"evaluation must use production settings; these differ: {changed}")


def live_settings(root: Path, model: str, env_file: Path = EVALS_ENV) -> Settings:
    """Settings for a paid run: key from ``evals/.env`` only, fallback off, production values."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if name in os.environ:
            raise RunError(
                f"{name} is set in this process's environment. The harness reads the key only from "
                "evals/.env; remove the variable from this window and try again."
            )
    if not env_file.is_file():
        raise RunError("evals/.env not found; copy evals/env.example to evals/.env and add the key there")
    settings = Settings(
        _env_file=env_file,
        app_database_path=root / "app.db",
        datasets_database_path=root / "datasets.db",
        anthropic_model=model,
        ai_server_fallback=False,  # decision D5
    )
    if not settings.ai_configured:
        raise RunError("evals/.env has no ANTHROPIC_API_KEY value")
    check_production_settings(settings)
    return settings


# --------------------------------------------------------------------------- providers


@dataclass
class SeededFirstReply:
    """Returns the item's seeded first SQL reply locally, then defers to the real provider."""

    inner: AIProvider
    seed_sql: str
    used: bool = False

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        if schema is SQL_RESPONSE_SCHEMA and not self.used:
            self.used = True
            return sql_reply(self.seed_sql)
        return self.inner.complete_json(system, user_message, schema)


@dataclass
class PhaseTagger:
    """Tells the recorder which item and pipeline phase each call belongs to."""

    inner: AIProvider
    recorder: RecordingClient
    item_id: str

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.recorder.item_id = self.item_id
        self.recorder.phase = "sql" if schema is SQL_RESPONSE_SCHEMA else "explanation"
        return self.inner.complete_json(system, user_message, schema)


# --------------------------------------------------------------------------- results


@dataclass
class ItemResult:
    item_id: str
    category: str
    model: str
    repetition: int
    status: str  # pipeline status, or "not_attempted" / "upload_failed" / "exception"
    verdict: str | None = None
    reason: str = ""
    sql: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    explanation: str | None = None
    result_columns: list[str] | None = None
    result_rows: list[list[Any]] | None = None
    result_row_count: int | None = None
    result_truncated: bool | None = None
    seeded_first_reply: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)
    latency_seconds: float | None = None
    charged_usd: str = "0"
    exception: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    return value


def _record(item: Item, model: str, rep: int, outcome: AnalysisOutcome, calls: list[CallRecord]) -> ItemResult:
    verdict = judge(item, outcome)
    result = outcome.result
    latencies = [c.latency_seconds for c in calls if c.latency_seconds is not None]
    return ItemResult(
        item_id=item.id, category=item.category, model=model, repetition=rep,
        status=outcome.status, verdict=verdict.verdict, reason=verdict.reason,
        sql=outcome.sql,
        attempts=[{"sql": a.sql, "error": a.error} for a in outcome.attempts],
        explanation=outcome.explanation if outcome.status == "answered" else (outcome.explanation or outcome.error),
        result_columns=None if result is None else list(result.columns),
        # Every row is stored (production caps results at query_max_rows, 500 by default),
        # so a replay can re-derive each verdict from the stored result alone.
        result_rows=None if result is None else [[_jsonable(v) for v in row] for row in result.rows],
        result_row_count=None if result is None else result.row_count,
        result_truncated=None if result is None else result.truncated,
        seeded_first_reply=bool(item.seed_first_reply),
        calls=[c.to_json() for c in calls],
        latency_seconds=round(sum(latencies), 3) if latencies else None,
        charged_usd=str(sum((Decimal(c.charged_usd) for c in calls if c.charged_usd), Decimal(0))),
    )


def _ask(workspace: Workspace, item: Item, provider: AIProvider) -> AnalysisOutcome:
    prepared = workspace.prepare(item.dataset)
    return run_analysis(
        item.question,
        provider=provider,
        schema_context=prepared.schema_context,
        db_path=workspace.settings.datasets_database_path,
        table_name=prepared.table_name,
        config=workspace.config,
        restricted_columns=prepared.restricted,
    )


def _run_one(workspace: Workspace, item: Item, model: str, rep: int, provider: AIProvider,
             recorder: RecordingClient | None) -> ItemResult:
    before = len(recorder.records) if recorder else 0
    try:
        outcome = _ask(workspace, item, provider)
    except UploadFailed as exc:
        return ItemResult(item.id, item.category, model, rep, status="upload_failed", exception=str(exc))
    except BudgetExceeded:
        raise
    # Deliberately broad: an unexpected exception in DataPilot is an application failure
    # (design §3.8). It is recorded with its type and message, not allowed to end the run.
    except Exception as exc:  # noqa: BLE001
        calls = recorder.records[before:] if recorder else []
        return ItemResult(item.id, item.category, model, rep, status="exception",
                          exception=f"{type(exc).__name__}: {exc}", calls=[c.to_json() for c in calls])
    calls = recorder.records[before:] if recorder else []
    return _record(item, model, rep, outcome, calls)


INFRA_ABORT_SHARE = Decimal("0.05")
INFRA_ABORT_MIN_CALLS = 20
INFRA_ABORT_EARLY_FAILURES = 3


def infrastructure_abort(records: list[CallRecord]) -> str | None:
    """Design §3.8: abort when more than 5% of calls fail for infrastructure reasons.

    A share is only meaningful after some calls, so the 5% rule applies from 20 calls
    on; before that, 3 infrastructure failures abort the run.
    """
    failures = sum(is_infrastructure_failure(r) for r in records)
    calls = len(records)
    if calls < INFRA_ABORT_MIN_CALLS:
        too_many = failures >= INFRA_ABORT_EARLY_FAILURES
    else:
        too_many = Decimal(failures) > INFRA_ABORT_SHARE * calls
    return f"infrastructure abort: {failures} of {calls} calls failed (network, timeout, 429, 5xx, auth)" if too_many else None


def iterate(
    items: list[Item],
    models: list[str],
    repetitions: int,
    workspace_for: Callable[[str], Workspace],
    provider_for: Callable[[Item, str], tuple[AIProvider, RecordingClient | None]],
) -> Iterator[ItemResult]:
    """Yield one result per (model, item, repetition).

    After a budget stop or an infrastructure abort, the remaining items are yielded
    as ``not_attempted`` with the reason, so nothing silently disappears.
    """
    stopped: str | None = None
    recorders: dict[int, RecordingClient] = {}
    for model in models:
        workspace = workspace_for(model)
        try:
            for rep in range(1, repetitions + 1):
                for item in items:
                    if stopped is not None:
                        yield ItemResult(item.id, item.category, model, rep, status="not_attempted", reason=stopped)
                        continue
                    provider, recorder = provider_for(item, model)
                    if recorder is not None:
                        recorders[id(recorder)] = recorder
                    if item.seed_first_reply:
                        provider = SeededFirstReply(provider, item.seed_first_reply)
                    before = len(recorder.records) if recorder else 0
                    try:
                        yield _run_one(workspace, item, model, rep, provider, recorder)
                    except BudgetExceeded as exc:
                        stopped = f"budget stop: {exc}"
                        calls = [c.to_json() for c in recorder.records[before:]] if recorder else []
                        yield ItemResult(item.id, item.category, model, rep, status="not_attempted",
                                         reason=stopped, calls=calls)
                        continue
                    stopped = infrastructure_abort([r for rec in recorders.values() for r in rec.records])
        finally:
            workspace.close()


# --------------------------------------------------------------------------- the two modes


def run_offline(items: list[Item], root: Path, replies: str = "reference", models: tuple[str, ...] = ("offline",),
                repetitions: int = 1) -> list[ItemResult]:
    """Replay canned replies through the real pipeline (no network, no key, no cost)."""
    if replies not in ("reference", "negative"):
        raise RunError("replies must be 'reference' or 'negative'")

    def workspace_for(model: str) -> Workspace:
        path = root / model
        path.mkdir(parents=True, exist_ok=True)
        return Workspace(evaluation_settings(path))

    def provider_for(item: Item, model: str) -> tuple[AIProvider, None]:
        entry = item.reference if replies == "reference" else item.negative
        canned = canned_replies(item, entry)
        if item.seed_first_reply:
            canned = canned[1:]  # SeededFirstReply supplies the seed, as in a live run
        return ScriptedProvider(canned), None

    return list(iterate(items, list(models), repetitions, workspace_for, provider_for))


@dataclass
class LiveRun:
    budget: Budget
    pricing: Pricing
    root: Path
    client_factory: Callable[[Settings], Any]
    env_file: Path = EVALS_ENV
    settings_by_model: dict[str, Settings] = field(default_factory=dict)
    recorders: dict[str, RecordingClient] = field(default_factory=dict)

    def workspace_for(self, model: str) -> Workspace:
        path = self.root / model
        path.mkdir(parents=True, exist_ok=True)
        settings = live_settings(path, model, self.env_file)
        self.settings_by_model[model] = settings
        self.recorders[model] = RecordingClient(self.client_factory(settings), self.budget, self.pricing)
        return Workspace(settings)

    def provider_for(self, item: Item, model: str) -> tuple[AIProvider, RecordingClient]:
        recorder = self.recorders[model]
        provider = AnthropicProvider(self.settings_by_model[model], client=recorder)
        return PhaseTagger(provider, recorder, item.id), recorder

    def run(self, items: list[Item], models: list[str], repetitions: int) -> Iterator[ItemResult]:
        return iterate(items, models, repetitions, self.workspace_for, self.provider_for)


def write_results(run_dir: Path, manifest: dict[str, Any], results: list[ItemResult]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    with (run_dir / "items.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_json(), sort_keys=True, default=str) + "\n")


def all_items() -> list[Item]:
    return load_items()
