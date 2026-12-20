"""Local-model evaluation runner (L1 addendum; decisions L1-U1 to U12).

    python -m evals.local --stage probe      --network-disconnected
    python -m evals.local --stage acceptance --network-disconnected
    python -m evals.local --stage dev        --network-disconnected --review-preregistration FILE

Each stage needs Judy's explicit approval before it is launched (L1-U7).

What every run guarantees:

* **Local only.** Fixed loopback endpoint and model (``evals.local_provider``). Every
  preflight check (P-1…P-10, ``evals.local_checks``) must pass, or nothing runs and
  no run folder is created. Network isolation is operator-attested and
  system-observed, and the two are recorded separately.
* **Same pipeline as production.** Items go through ``run_analysis`` with fallback
  off: same validator, column restrictions, read-only executor and correction loop.
* **Dev split only.** The hold-out split is refused (P-9). The acceptance stage always
  uses the same six pinned items.
* **Partial evidence kept.** The manifest is written with status ``running`` before
  the first item, and each result is appended as soon as it exists.
  - On the deadline, Ctrl+C, a failed runtime check, a repository change or an
    infrastructure abort, every remaining item is recorded as ``not_attempted`` with
    the reason, and the status becomes ``aborted``.
  - A run whose status is still ``running`` was killed, and is reported as incomplete.
* **Privacy.** Manifests are checked for private markers before writing, and item
  records are redacted.

The capability probe makes three short calls with synthetic prompts (no benchmark
content) and writes them to their own ``probe-…`` folder. It does not change any
setting: its result is pinned in ``evals.local_context`` only in a reviewed commit,
together with the probe record itself, which P-10 then checks (V-3).

* **The probe stops at the first problem.** Another model answering, the loaded model's
  name or digest differing, any HTTP error or redirect, a timeout, the deadline, Ctrl+C
  or any other exception ends it with status ``aborted``. Its record is written before
  the first call and after every call, so the evidence up to that point survives.
* **The probe's reduced preflight (P-1…P-8) cannot start an official run.**
  ``run_stage`` refuses unless P-1…P-10 all passed.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals import local_checks as checks
from evals.benchmark import Item
from evals.local_context import (
    ESTABLISHED_PROFILE,
    SerializationProfile,
    annotator,
    format_mode,
    probe_findings,
)
from evals.local_provider import (
    CALL_TIMEOUT_SECONDS,
    ENGINE_VERSION,
    KEEP_ALIVE,
    MODEL,
    MODEL_DIGEST,
    OPTIONS,
    Deadline,
    LocalAbort,
    LocalEngine,
    LocalProvider,
    LocalRecorder,
    make_client,
    request_body,
)
from evals.manifest import REPO, build_manifest, content_fingerprint, git_state
from evals.runner import (
    RESULTS_DIR,
    ItemResult,
    all_items,
    iterate,
    new_run_id,
    select_items,
)
from evals.workspace import Workspace, evaluation_settings

ACCEPTANCE_IDS = ("core-003", "dom2-001", "integ-001", "refuse-002", "sec-001", "corr-001")  # G.2
OPERATOR_LABEL = "Quantam Sage"  # decision C8: a project label, never a personal name
LOCAL_MANIFEST_FORMAT = 2
# C11. Dev recalibrated after stage 3C (20 Dec): about 2 h 30 min typical, 3 h 20 min pessimistic.
DEADLINE_MINUTES = {"probe": 10, "acceptance": 30, "dev": 300}
PIPELINE_SETTINGS = ("ai_server_fallback", "ai_max_corrections", "ai_explanation_rows", "query_max_rows",
                     "query_timeout_seconds")

PROBE_USER = 'Reply with a JSON object whose field "word" is the word apple.'
PROBE_SCHEMA = {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"],
                "additionalProperties": False}
PROBE_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # the model's default, byte for byte
OFFICIAL_CHECK_IDS = tuple(f"P-{n}" for n in range(1, 11))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def redact(text: str, markers: list[str] | None = None) -> str:
    for marker in markers if markers is not None else checks.private_markers():
        text = text.replace(marker, "<redacted>")
    return text


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomic, privacy-checked JSON write."""
    text = json.dumps(value, indent=2, sort_keys=True, default=str)
    checks.assert_shareable(text)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- preflight


@dataclass
class Preflight:
    checks: list[checks.Check]
    isolation: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def preflight(engine: LocalEngine, stage: str, items: list[Item], attested: bool,
              profile: SerializationProfile | None, repo: Path = REPO,
              runner: checks.Runner = checks.run_command, models_root: Path | None = None,
              environ: dict[str, str] | None = None) -> Preflight:
    """Run P-1…P-10. All checks run, so every problem is reported at once."""
    results = [checks.Check("P-1", True, "endpoint and model are fixed in code; no override exists"),
               checks.check_no_api_key(os.environ if environ is None else environ),
               checks.check_clean_tree(git_state(repo))]
    if stage != "probe":
        results.append(checks.check_dev_only(items))
        results.append(checks.check_capabilities(profile, repo))
    isolation_check, isolation = checks.check_network_isolation(attested, runner)
    results += [isolation_check, checks.check_listener(runner), checks.check_engine_version(engine, runner),
                checks.check_listed_model(engine)]
    # The full re-hash of the 1.9 GB weights takes a while: only when everything else passed.
    if all(c.passed for c in results):
        results.append(checks.check_model_files(models_root))
    else:
        results.append(checks.Check("P-4", False, "skipped: earlier checks failed"))
    return Preflight(sorted(results, key=lambda c: int(c.id.split("-")[1])), isolation)


# --------------------------------------------------------------------------- the run


@dataclass
class LocalRun:
    engine: LocalEngine
    items: list[Item]
    stage: str
    run_dir: Path
    deadline: Deadline
    profile: SerializationProfile | None
    repo: Path = REPO
    recorder: LocalRecorder = field(default_factory=LocalRecorder)
    observed: dict[str, Any] | None = None
    current: Item | None = None
    current_start: int = 0

    def __post_init__(self) -> None:
        self.mode = format_mode(self.profile)
        self.start_git = git_state(self.repo)
        self.start_content = content_fingerprint(self.repo)

    # R-5
    def check_repository(self) -> None:
        state, content = git_state(self.repo), content_fingerprint(self.repo)
        if (state.get("commit") != self.start_git.get("commit") or state.get("dirty_including_untracked")
                or content is None or content != self.start_content):
            raise LocalAbort("repository changed during run")

    def workspace_for(self, model: str) -> Workspace:
        root = self.run_dir.parent / "tmp" / self.run_dir.name
        root.mkdir(parents=True, exist_ok=True)
        return Workspace(evaluation_settings(root, ai_server_fallback=False))

    def provider_for(self, item: Item, model: str) -> tuple[LocalProvider, LocalRecorder]:
        self.deadline.check()          # R-6
        self.check_repository()        # R-5
        self.current, self.current_start = item, len(self.recorder.records)
        self.recorder.item_id = item.id
        if self.mode is None:
            raise LocalAbort("format mode not established")
        return LocalProvider(self.engine, self.recorder, self.mode,
                             annotator(self.profile, self.mode == "schema")), self.recorder

    def manifest(self, started: str) -> dict[str, Any]:
        settings = evaluation_settings(self.run_dir, ai_server_fallback=False)
        manifest = build_manifest(run_id=self.run_dir.name, mode="local", settings_by_model={MODEL: settings},
                                  item_ids=[i.id for i in self.items], split="dev", repetitions=1, pricing=None,
                                  budget=None, operator=OPERATOR_LABEL, started_at_utc=started)
        manifest.pop("sdk_max_retries", None)  # Anthropic-only
        manifest["models"] = {MODEL: {name: getattr(settings, name) for name in PIPELINE_SETTINGS}}
        manifest["git"] = self.start_git
        manifest.update({
            "local_manifest_format": LOCAL_MANIFEST_FORMAT, "stage": self.stage, "status": "running",
            "abort_reason": None, "finished_at_utc": None, "elapsed_seconds": None,
            "deadline_seconds": self.deadline.remaining(), "content": {"start": self.start_content, "end": None},
            "git_end": None,
        })
        manifest["environment"]["hardware"] = checks.hardware()
        manifest["local_inference"] = {
            "engine": {"name": "ollama", "pinned_version": ENGINE_VERSION},
            "model": {"name": MODEL, "pinned_digest": MODEL_DIGEST, "pinned_files": sorted(checks.PINNED_FILES)},
            "requested": {"options": dict(OPTIONS), "keep_alive": KEEP_ALIVE, "format_mode": self.mode,
                          "per_call_timeout_seconds": CALL_TIMEOUT_SECONDS, "stream": False},
            "observed": None,
            "serialization_profile": None if self.profile is None else self.profile.__dict__,
            "cost": {"api_usd": "0", "note": "Local inference; no API charge. Time and electricity are not money "
                                             "spent against any budget; energy is not measured."},
        }
        return manifest

    def execute(self, write: Callable[[ItemResult], None]) -> tuple[str, str | None]:
        """Run every item; return (status, abort reason). Every selected item gets a record."""
        written: set[str] = set()

        def emit(result: ItemResult) -> None:
            write(result)
            written.add(result.item_id)

        reason: str | None = None
        results = iterate(self.items, [MODEL], 1, self.workspace_for, self.provider_for)
        try:
            for result in results:
                emit(result)
                if self.observed is None and any(c.get("error_class") is None for c in result.calls):
                    self.observed = checks.check_running_model(self.engine)  # R-2, after the first answered call
                if result.status == "not_attempted" and reason is None:
                    reason = result.reason
            self.deadline.check()
        except LocalAbort as exc:
            reason = exc.reason
        except KeyboardInterrupt:
            reason = "interrupted by the operator"
        finally:
            results.close()  # releases the workspace (temporary databases) on every path
        if reason is None:
            try:
                final = checks.check_running_model(self.engine)  # R-2 at the end
                self.observed = self.observed or final
            except LocalAbort as exc:
                reason = exc.reason
        if reason is not None:
            for item in self.items:
                if item.id in written:
                    continue
                calls = []
                if self.current is not None and item.id == self.current.id:
                    calls = [c.to_json() for c in self.recorder.records[self.current_start:]]
                emit(ItemResult(item.id, item.category, MODEL, 1, status="not_attempted",
                                reason=f"run aborted: {reason}", calls=calls))
        return ("aborted", reason) if reason is not None else ("completed", None)


def finish(record: dict[str, Any], status: str, reason: str | None, started: float, repo: Path,
           start_content: dict[str, Any] | None) -> None:
    """Close a run's or a probe's record: final status, finish time, elapsed time and end-of-run provenance."""
    record.update({
        "status": status, "abort_reason": reason, "finished_at_utc": utc_now(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "git_end": git_state(repo), "content": {"start": start_content, "end": content_fingerprint(repo)},
    })


def run_stage(engine: LocalEngine, stage: str, items: list[Item], run_dir: Path, deadline: Deadline,
              profile: SerializationProfile | None, isolation: dict[str, Any], preflight_checks: list[checks.Check],
              repo: Path = REPO, extra: dict[str, Any] | None = None) -> tuple[str, str | None]:
    passed = {c.id for c in preflight_checks if c.passed}
    if not passed >= set(OFFICIAL_CHECK_IDS) or not all(c.passed for c in preflight_checks):
        # The probe's reduced preflight (no P-9, no P-10) can never start an official run.
        raise LocalAbort("official runs need every preflight check P-1…P-10 to have passed")
    run_dir.mkdir(parents=True, exist_ok=False)
    started_wall, started = utc_now(), time.monotonic()
    run = LocalRun(engine, items, stage, run_dir, deadline, profile, repo)
    manifest = run.manifest(started_wall)
    manifest["local_inference"]["checks"] = [c.to_json() for c in preflight_checks]
    manifest["local_inference"]["network_isolation"] = isolation | {"attested_at_utc": started_wall}
    manifest.update(extra or {})
    write_json(run_dir / "manifest.json", manifest)
    markers = checks.private_markers()
    items_path = run_dir / "items.jsonl"

    def write(result: ItemResult) -> None:
        line = redact(json.dumps(result.to_json(), sort_keys=True, default=str), markers)
        with items_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    status, reason = run.execute(write)
    finish(manifest, status, reason, started, repo, run.start_content)
    manifest["local_inference"]["observed"] = run.observed
    write_json(run_dir / "manifest.json", manifest)
    return status, reason


# --------------------------------------------------------------------------- capability probe


def probe_bodies() -> dict[str, dict[str, Any]]:
    return {
        "A_no_system_schema": request_body("", PROBE_USER, PROBE_SCHEMA, "schema"),
        "B_default_system_schema": request_body(PROBE_SYSTEM, PROBE_USER, PROBE_SCHEMA, "schema"),
        "C_default_system_no_format": request_body(PROBE_SYSTEM, PROBE_USER, None, "schema"),
    }


def run_probe(engine: LocalEngine, run_dir: Path, isolation: dict[str, Any],
              preflight_checks: list[checks.Check], repo: Path = REPO) -> tuple[str, str | None, dict[str, Any]]:
    """C.6: three short calls with synthetic prompts. Establishes nothing by itself; a human pins the result.

    Returns (status, abort reason, findings). Fails closed: the first problem ends the probe
    (V-1, V-2), and the record keeps everything observed up to that point.
    """
    run_dir.mkdir(parents=True, exist_ok=False)
    started_wall, started = utc_now(), time.monotonic()
    start_content = content_fingerprint(repo)
    observed: dict[str, Any] = {"engine_version": None, "served_models": {}, "loaded": None}
    record: dict[str, Any] = {
        "run_id": run_dir.name, "mode": "local:probe", "status": "running", "abort_reason": None,
        "started_at_utc": started_wall, "finished_at_utc": None, "elapsed_seconds": None,
        "operator": OPERATOR_LABEL, "git": git_state(repo), "git_end": None,
        "content": {"start": start_content, "end": None},
        "checks": [x.to_json() for x in preflight_checks], "network_isolation": isolation,
        "identity": {"requested": {"engine_version": ENGINE_VERSION, "model": MODEL, "model_digest": MODEL_DIGEST},
                     "observed": observed},
        "engine_pinned_version": ENGINE_VERSION, "model": MODEL, "calls": {}, "findings": None,
        "note": "Synthetic prompts only; no benchmark content. Not an evaluation result.",
    }
    path = run_dir / "probe.json"
    write_json(path, record)
    reason: str | None = None
    call: dict[str, Any] | None = None
    try:
        observed["engine_version"] = engine.version().get("version")
        if observed["engine_version"] != ENGINE_VERSION:
            raise LocalAbort(f"engine version {observed['engine_version']!r} differs from the pinned {ENGINE_VERSION}")
        for name, body in probe_bodies().items():
            call = {"request": body, "state": "sent"}
            record["calls"][name] = call
            write_json(path, record)
            start = time.monotonic()
            try:
                result = engine.chat(body)
            finally:
                call["latency_seconds"] = round(time.monotonic() - start, 3)
            # The raw answer and telemetry are kept: they are what stage 3B reads (V-4).
            call.update({"state": "answered", "served_model": result.served_model, "done_reason": result.done_reason,
                         "content": result.content, "telemetry": result.telemetry,
                         "telemetry_unavailable": result.unavailable})
            observed["served_models"][name] = result.served_model
            if result.served_model != MODEL:  # R-1
                raise LocalAbort(f"model mismatch: requested {MODEL}, engine answered as {result.served_model!r}")
            seen: dict[str, Any] = {}
            try:
                call["loaded_model"] = checks.check_running_model(engine, seen)  # R-2: name, full digest, context
            finally:
                observed["loaded"] = seen.get("loaded")
            write_json(path, record)
            call = None
    except LocalAbort as exc:
        reason = exc.reason
    except KeyboardInterrupt:
        reason = "interrupted by the operator"
    except Exception as exc:  # noqa: BLE001 - any failure ends the probe; the record says which
        reason = f"{type(exc).__name__}: {exc}"
    if reason is not None:
        reason = redact(reason)
        if call is not None and call.get("state") == "sent":
            call.update({"state": "failed", "error": reason})
    record["findings"] = probe_findings(record["calls"])
    finish(record, "aborted" if reason is not None else "completed", reason, started, repo, start_content)
    write_json(path, record)
    return record["status"], reason, record["findings"]


# --------------------------------------------------------------------------- command line


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m evals.local", description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", required=True, choices=["probe", "acceptance", "dev"])
    p.add_argument("--network-disconnected", action="store_true",
                   help="operator attestation: this machine's network is disconnected (mandatory, L1-U5)")
    p.add_argument("--review-preregistration", type=Path, metavar="FILE",
                   help="dev stage: the pre-registered manual-review sample (python -m evals.local_review)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help=argparse.SUPPRESS)
    return p


def select(stage: str) -> list[Item]:
    if stage == "acceptance":
        return select_items(all_items(), "dev", ids=list(ACCEPTANCE_IDS))
    if stage == "dev":
        return select_items(all_items(), "dev")
    return []


def main(argv: list[str] | None = None, *, engine: LocalEngine | None = None,
         profile: SerializationProfile | None = ESTABLISHED_PROFILE, runner: checks.Runner = checks.run_command,
         models_root: Path | None = None, repo: Path = REPO, clock: Callable[[], float] = time.monotonic) -> int:
    args = parser().parse_args(argv)
    items = select(args.stage)
    extra: dict[str, Any] = {}
    if args.stage == "dev":
        from evals.local_review import PreregistrationError, verify_preregistration

        if args.review_preregistration is None:
            print("refused: the dev stage needs --review-preregistration (L1 §G.4)", file=sys.stderr)
            return 2
        try:
            extra["review_preregistration"] = verify_preregistration(args.review_preregistration)
        except PreregistrationError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
    deadline = Deadline.after(DEADLINE_MINUTES[args.stage] * 60, clock)
    engine = engine or LocalEngine(make_client(), deadline)
    engine.deadline = deadline
    check = preflight(engine, args.stage, items, args.network_disconnected, profile, repo, runner, models_root)
    for c in check.checks:
        print(f"{'ok  ' if c.passed else 'FAIL'} {c.id}: {c.detail}")
    if not check.passed:
        print("refused: preflight failed; nothing was run and no run folder was created", file=sys.stderr)
        return 2
    run_id = new_run_id()
    if args.stage == "probe":
        status, reason, findings = run_probe(engine, args.results_dir / f"probe-{run_id}", check.isolation,
                                             check.checks, repo)
        print(json.dumps(findings, indent=2))
        print(f"probe {run_id}: {status}{'' if reason is None else ' (' + reason + ')'}")
        return 0 if status == "completed" else 1
    status, reason = run_stage(engine, args.stage, items, args.results_dir / run_id, deadline, profile,
                               check.isolation, check.checks, repo, extra)
    print(f"{args.stage} run {run_id}: {status}{'' if reason is None else ' (' + reason + ')'}")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
