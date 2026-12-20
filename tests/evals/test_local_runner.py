"""Local runner lifecycle, against a fake engine on httpx.MockTransport. No real engine is contacted."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.services.analysis_pipeline import SQL_RESPONSE_SCHEMA
from evals import local
from evals import local_checks as lc
from evals.benchmark import assign_splits
from evals.local_context import SerializationProfile
from evals.local_provider import MODEL, MODEL_DIGEST, Deadline, LocalEngine, make_client
from evals.runner import all_items
from evals.scripted import CANNED_EXPLANATION, reply_for

PROFILE = SerializationProfile("probe-test", schema_format_supported=True, explicit_system_replaces_default=True,
                               schema_format_inserts_prompt_text=False)
ITEMS = all_items()
BY_ID = {i.id: i for i in ITEMS}
CLEAN = {"commit": "a" * 40, "dirty": False, "untracked": [], "dirty_including_untracked": False}
REAL_ISOLATION = lc.check_network_isolation
CONTENT = {"sha256": "c" * 64, "files": 1, "scope": ["app", "evals", "requirements.txt"]}
FULL_PREFLIGHT = [lc.Check(i, True, "ok") for i in local.OFFICIAL_CHECK_IDS]


class FakeEngine:
    """Answers each item with its reference reply; scripted faults can be injected per call number."""

    def __init__(self, clock: list[float] | None = None, step: float = 0.0, fault: dict[int, Any] | None = None,
                 served: str = MODEL, context_length: int = 8192, ps: dict[str, Any] | None = None,
                 ps_fault: dict[int, httpx.Response] | None = None) -> None:
        self.clock, self.step, self.fault = clock, step, fault or {}
        self.served, self.context_length = served, context_length
        self.ps = ps or {"size": 1, "size_vram": 0, "expires_at": "x"}
        self.ps_fault, self.ps_calls = ps_fault or {}, 0
        self.chats = 0
        self.seen_status: list[str] = []
        self.run_dir: Path | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            self.ps_calls += 1
            if self.ps_calls in self.ps_fault:
                return self.ps_fault[self.ps_calls]
            return httpx.Response(200, json={"models": [{"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST,
                                                         "context_length": self.context_length, **self.ps}]})
        body = json.loads(request.content)
        self.chats += 1
        if self.run_dir is not None and (self.run_dir / "manifest.json").exists():
            self.seen_status.append(json.loads((self.run_dir / "manifest.json").read_text())["status"])
        if self.clock is not None:
            self.clock[0] += self.step
        fault = self.fault.get(self.chats)
        if isinstance(fault, BaseException):
            raise fault
        if isinstance(fault, httpx.Response):
            return fault
        user = body["messages"][-1]["content"]
        if body["format"] == SQL_RESPONSE_SCHEMA:
            item = max((i for i in ITEMS if i.question in user), key=lambda i: len(i.question))
            content = reply_for(item.reference)
        else:
            content = CANNED_EXPLANATION
        return httpx.Response(200, json={"model": self.served, "done_reason": "stop", "prompt_eval_count": 500,
                                         "prompt_eval_cached_count": 0, "eval_count": 30, "eval_duration": 10**9,
                                         "total_duration": 2 * 10**9, "load_duration": 10**6,
                                         "prompt_eval_duration": 10**8, "message": {"content": json.dumps(content)}})

    def engine(self, deadline: Deadline | None = None) -> LocalEngine:
        return LocalEngine(make_client(httpx.MockTransport(self.handler)), deadline)


@pytest.fixture(autouse=True)
def fixed_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local, "git_state", lambda repo=None: dict(CLEAN))
    monkeypatch.setattr(local, "content_fingerprint", lambda repo=None: dict(CONTENT))


def run(tmp_path: Path, fake: FakeEngine, ids: list[str], deadline: Deadline | None = None,
        profile: SerializationProfile | None = PROFILE) -> tuple[str, str | None, dict, list[dict]]:
    deadline = deadline or Deadline(None)
    run_dir = tmp_path / "results" / "run-1"
    fake.run_dir = run_dir
    items = [BY_ID[i] for i in ids]
    status, reason = local.run_stage(fake.engine(deadline), "acceptance", items, run_dir, deadline, profile,
                                     {"operator_attested": True, "system_reported": {"physical": {"Disconnected": 1}}},
                                     FULL_PREFLIGHT)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    return status, reason, manifest, records


# --------------------------------------------------------------------------- selection


def test_acceptance_selection_is_the_fixed_six_dev_items() -> None:
    splits = assign_splits(ITEMS)
    chosen = local.select("acceptance")
    assert {i.id for i in chosen} == set(local.ACCEPTANCE_IDS)
    assert local.ACCEPTANCE_IDS == ("core-003", "dom2-001", "integ-001", "refuse-002", "sec-001", "corr-001")
    assert len(chosen) == 6 and all(splits[i.id] == "dev" for i in chosen)


def test_dev_selection_is_the_whole_dev_split_and_never_holdout() -> None:
    splits = assign_splits(ITEMS)
    chosen = local.select("dev")
    assert len(chosen) == 106 and all(splits[i.id] == "dev" for i in chosen)


def test_the_command_line_has_no_way_to_choose_items_split_endpoint_or_model() -> None:
    options = {a for action in local.parser()._actions for a in action.option_strings}
    assert not options & {"--split", "--ids", "--limit", "--holdout", "--model", "--endpoint", "--host", "--live"}
    with pytest.raises(SystemExit):
        local.parser().parse_args(["--stage", "holdout"])


# --------------------------------------------------------------------------- preflight


def all_passing(monkeypatch: pytest.MonkeyPatch) -> None:
    def ok(check_id: str) -> lc.Check:
        return lc.Check(check_id, True, "ok")

    monkeypatch.setattr(lc, "check_network_isolation", lambda attested, runner: (ok("P-6"), {"operator_attested": attested}))
    monkeypatch.setattr(lc, "check_listener", lambda runner: ok("P-5"))
    monkeypatch.setattr(lc, "check_engine_version", lambda engine, runner: ok("P-2"))
    monkeypatch.setattr(lc, "check_listed_model", lambda engine: ok("P-3"))
    monkeypatch.setattr(lc, "check_model_files", lambda root: ok("P-4"))
    monkeypatch.setattr(lc, "check_no_api_key", lambda environ: ok("P-7"))


def test_official_runs_fail_closed_until_a_probe_result_is_pinned(tmp_path: Path, monkeypatch, capsys) -> None:
    # Stage 3B pinned a profile, so "not pinned" is now passed explicitly (it used to be the default).
    all_passing(monkeypatch)
    fake = FakeEngine()
    code = local.main(["--stage", "acceptance", "--network-disconnected", "--results-dir", str(tmp_path)],
                      engine=fake.engine(), profile=None)
    out = capsys.readouterr()
    assert code == 2 and "FAIL P-10" in out.out and "no run folder was created" in out.err
    assert list(tmp_path.iterdir()) == [] and fake.chats == 0


def test_pinned_profile_without_its_evidence_fails_closed(tmp_path: Path, monkeypatch, capsys) -> None:
    # The default (pinned) profile, but a repository that does not hold its probe record.
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_clean_tree", lambda repo: lc.Check("P-8", True, "ok"))
    fake = FakeEngine()
    results = tmp_path / "results"
    code = local.main(["--stage", "acceptance", "--network-disconnected", "--results-dir", str(results)],
                      engine=fake.engine(), repo=tmp_path)
    out = capsys.readouterr()
    assert code == 2 and "FAIL P-10" in out.out and "is missing" in out.out
    assert not results.exists() and fake.chats == 0


def test_any_failed_check_refuses_before_anything_is_sent(tmp_path: Path, monkeypatch, capsys) -> None:
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_engine_version", lambda engine, runner: lc.Check("P-2", False, "0.40.24"))
    fake = FakeEngine()
    code = local.main(["--stage", "acceptance", "--network-disconnected", "--results-dir", str(tmp_path)],
                      engine=fake.engine(), profile=PROFILE)
    assert code == 2 and "FAIL P-2" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [] and fake.chats == 0


def test_model_files_are_not_rehashed_when_other_checks_fail(monkeypatch) -> None:
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_listener", lambda runner: lc.Check("P-5", False, "python"))
    monkeypatch.setattr(lc, "check_model_files", lambda root: pytest.fail("must not hash 1.9 GB needlessly"))
    result = local.preflight(FakeEngine().engine(), "acceptance", local.select("acceptance"), True, PROFILE)
    assert not result.passed and [c.id for c in result.checks][-1] == "P-10"


def test_without_attestation_nothing_runs(tmp_path: Path, monkeypatch, capsys) -> None:
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_network_isolation", REAL_ISOLATION)
    code = local.main(["--stage", "acceptance", "--results-dir", str(tmp_path)], engine=FakeEngine().engine(),
                      profile=PROFILE)
    assert code == 2 and list(tmp_path.iterdir()) == []


def test_preflight_requires_a_fully_clean_tree(monkeypatch) -> None:
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_capabilities", lambda profile, repo: lc.Check("P-10", True, "ok"))  # isolate P-8
    monkeypatch.setattr(local, "git_state", lambda repo=None: CLEAN | {"untracked": ["x.py"],
                                                                        "dirty_including_untracked": True})
    result = local.preflight(FakeEngine().engine(), "acceptance", local.select("acceptance"), True, PROFILE)
    assert [c.id for c in result.checks if not c.passed] == ["P-4", "P-8"]  # P-4 skipped because P-8 failed


# --------------------------------------------------------------------------- a run


def test_completed_run_records_every_item_and_local_provenance(tmp_path: Path) -> None:
    fake = FakeEngine()
    status, reason, manifest, records = run(tmp_path, fake, ["core-003", "refuse-002"])
    assert (status, reason) == ("completed", None)
    assert [r["item_id"] for r in records] == ["core-003", "refuse-002"]
    assert manifest["status"] == "completed" and manifest["local_manifest_format"] == 2
    assert manifest["operator"] == "Quantam Sage" and manifest["mode"] == "local"
    assert manifest["local_inference"]["observed"]["context_length"] == 8192
    assert manifest["local_inference"]["requested"]["options"]["num_ctx"] == 8192
    assert manifest["local_inference"]["network_isolation"]["operator_attested"] is True
    assert manifest["content"] == {"start": CONTENT, "end": CONTENT}
    assert "anthropic_model" not in json.dumps(manifest["models"]) and "sdk_max_retries" not in manifest
    assert manifest["local_inference"]["cost"]["api_usd"] == "0"
    calls = [c for r in records for c in r["calls"]]
    assert calls
    for call in calls:  # verified exactly when the byte bound fits; never from telemetry
        completeness = call["params"]["input_completeness"]
        fits = completeness["byte_bound"] <= completeness["usable_context_tokens"]
        assert completeness["state"] == ("input_verified_complete" if fits else "input_completeness_unverified")
    assert all(c["usage"]["input_tokens"] == 500 for c in calls)


def test_manifest_says_running_before_the_first_call(tmp_path: Path) -> None:
    fake = FakeEngine()
    run(tmp_path, fake, ["core-003"])
    assert fake.seen_status and set(fake.seen_status) == {"running"}


def test_unestablished_profile_records_unverified_completeness(tmp_path: Path) -> None:
    # The runner itself refuses to run without a format mode; the classifier is exercised in test_local_context.
    status, reason, _, records = run(tmp_path, FakeEngine(), ["core-003", "refuse-002"], profile=None)
    assert status == "aborted" and reason == "format mode not established"
    assert [r["status"] for r in records] == ["not_attempted", "not_attempted"]


def test_run_deadline_stops_the_run_and_accounts_for_every_item(tmp_path: Path) -> None:
    clock = [0.0]
    deadline = Deadline(at=100.0, clock=lambda: clock[0])
    fake = FakeEngine(clock=clock, step=40.0)  # each call takes 40 s; the deadline falls in item 2
    ids = ["core-003", "dom2-001", "integ-001", "refuse-002"]
    status, reason, manifest, records = run(tmp_path, fake, ids, deadline)
    assert status == "aborted" and "deadline" in reason
    assert [r["item_id"] for r in records] == ids  # nothing silently disappears
    assert records[0]["status"] == "answered"
    assert all(r["status"] == "not_attempted" and "deadline" in r["reason"] for r in records[1:])
    assert manifest["status"] == "aborted" and manifest["abort_reason"] == reason


def test_in_flight_item_keeps_its_calls_when_interrupted(tmp_path: Path) -> None:
    fake = FakeEngine(fault={2: KeyboardInterrupt()})  # Ctrl+C during item 1's explanation call
    status, reason, _, records = run(tmp_path, fake, ["core-003", "dom2-001"])
    assert (status, reason) == ("aborted", "interrupted by the operator")
    assert [r["item_id"] for r in records] == ["core-003", "dom2-001"]
    assert records[0]["status"] == "not_attempted" and len(records[0]["calls"]) == 2
    assert records[0]["calls"][1]["error_class"] == "KeyboardInterrupt"
    assert records[1]["calls"] == []


def test_repository_change_during_a_run_aborts(tmp_path: Path, monkeypatch) -> None:
    fingerprints = iter([CONTENT, CONTENT, CONTENT | {"sha256": "d" * 64}])
    monkeypatch.setattr(local, "content_fingerprint", lambda repo=None: next(fingerprints, CONTENT | {"sha256": "d" * 64}))
    status, reason, _, records = run(tmp_path, FakeEngine(), ["core-003", "dom2-001", "integ-001"])
    assert status == "aborted" and reason == "repository changed during run"
    assert [r["status"] for r in records] == ["answered", "not_attempted", "not_attempted"]


def test_served_model_mismatch_aborts(tmp_path: Path) -> None:
    status, reason, _, records = run(tmp_path, FakeEngine(served="qwen2.5-coder:7b"), ["core-003", "dom2-001"])
    assert status == "aborted" and "model mismatch" in reason
    assert records[0]["calls"][0]["model_mismatch"] is True


def test_loaded_context_below_the_request_aborts(tmp_path: Path) -> None:
    status, reason, _, records = run(tmp_path, FakeEngine(context_length=4096), ["core-003", "dom2-001"])
    assert status == "aborted" and "R-2" in reason
    assert len(records) == 2


def test_engine_failures_end_in_the_existing_infrastructure_abort(tmp_path: Path) -> None:
    down = {n: httpx.ConnectError("refused") for n in range(1, 50)}
    status, reason, _, records = run(tmp_path, FakeEngine(fault=down), ["core-003", "dom2-001", "integ-001",
                                                                         "refuse-002", "sec-001"])
    assert status == "aborted" and "infrastructure" in reason
    assert len(records) == 5 and records[-1]["status"] == "not_attempted"


def test_existing_run_folder_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "results" / "run-1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(tmp_path, FakeEngine(), ["core-003"])


def test_item_records_are_redacted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lc, "private_markers", lambda: ["SELECT"])
    _, _, _, records = run(tmp_path, FakeEngine(), ["core-003"])
    assert "SELECT" not in json.dumps(records) and "<redacted>" in json.dumps(records)


# --------------------------------------------------------------------------- capability probe


def probe_engine(chat, ps: dict | httpx.Response | None = None, version: str = "0.40.23") -> LocalEngine:
    """A fake engine for the probe: /api/version, /api/ps (the pinned model by default) and ``chat``."""
    loaded = {"models": [{"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST, "context_length": 8192}]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": version})
        if request.url.path == "/api/ps":
            reply = loaded if ps is None else ps
            return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)
        return chat(request)

    return LocalEngine(make_client(httpx.MockTransport(handler)))


def test_probe_uses_synthetic_prompts_and_writes_its_own_folder(tmp_path: Path) -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = 120  # same total with and without an explicit default system message, and with no format
        return httpx.Response(200, json={"model": MODEL, "done_reason": "stop", "prompt_eval_count": prompt,
                                         "eval_count": 6, "message": {"content": '{"word": "apple"}'}})

    engine = probe_engine(handler)
    folder = tmp_path / "probe-1"
    status, reason, findings = local.run_probe(engine, folder, {"operator_attested": True}, [])
    assert (status, reason) == ("completed", None)
    assert len(sent) == 3 and (folder / "probe.json").exists()
    questions = [i.question for i in ITEMS]
    assert not any(q in json.dumps(sent) for q in questions)
    assert findings["schema_format_supported"] is True
    assert findings["explicit_system_replaces_default"] is True
    assert findings["schema_format_inserts_prompt_text"] is False
    assert "not pinned" in findings["status"]


def test_probe_reports_schema_text_insertion_and_unsupported_schema(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = 150 if isinstance(body.get("format"), dict) else 120
        return httpx.Response(200, json={"model": MODEL, "done_reason": "stop", "prompt_eval_count": prompt,
                                         "eval_count": 6, "message": {"content": '{"other": 1}'}})

    _, _, findings = local.run_probe(probe_engine(handler), tmp_path / "probe-2", {}, [])
    assert findings["schema_format_inserts_prompt_text"] is True
    assert findings["schema_format_supported"] is False


def answer(model: str = MODEL, content: str = '{"word": "apple"}', prompt: int = 120):
    def chat(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": model, "done_reason": "stop", "prompt_eval_count": prompt,
                                         "prompt_eval_cached_count": 0, "eval_count": 6,
                                         "message": {"content": content}})

    return chat


def probe_record(folder: Path) -> dict:
    return json.loads((folder / "probe.json").read_text(encoding="utf-8"))


def test_probe_aborts_when_another_model_answers(tmp_path: Path) -> None:
    folder = tmp_path / "probe-v1a"
    status, reason, _ = local.run_probe(probe_engine(answer(model="qwen2.5-coder:7b")), folder, {}, [])
    record = probe_record(folder)
    assert status == "aborted" and "model mismatch" in reason
    assert list(record["calls"]) == ["A_no_system_schema"]  # B and C were never sent
    assert record["identity"]["requested"]["model"] == MODEL
    assert record["identity"]["observed"]["served_models"] == {"A_no_system_schema": "qwen2.5-coder:7b"}


@pytest.mark.parametrize("entry", [
    {"name": MODEL, "model": MODEL, "digest": "0" * 64, "context_length": 8192},               # other weights
    {"name": "qwen2.5-coder:7b", "model": "qwen2.5-coder:7b", "digest": MODEL_DIGEST, "context_length": 8192},
])
def test_probe_aborts_when_the_loaded_model_differs(tmp_path: Path, entry: dict) -> None:
    folder = tmp_path / "probe-v1b"
    status, reason, _ = local.run_probe(probe_engine(answer(), ps={"models": [entry]}), folder, {}, [])
    record = probe_record(folder)
    assert status == "aborted" and "R-2" in reason and list(record["calls"]) == ["A_no_system_schema"]
    loaded = record["identity"]["observed"]["loaded"]  # recorded even though the check failed
    assert loaded == [{"name": entry["name"], "model": entry["model"], "digest": entry["digest"]}]


def test_probe_records_the_observed_identity_when_it_matches(tmp_path: Path) -> None:
    folder = tmp_path / "probe-v1c"
    assert local.run_probe(probe_engine(answer()), folder, {}, [])[0] == "completed"
    observed = probe_record(folder)["identity"]["observed"]
    assert observed["engine_version"] == "0.40.23"
    assert set(observed["served_models"].values()) == {MODEL} and len(observed["served_models"]) == 3
    assert observed["loaded"] == [{"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST}]


def test_probe_aborts_before_any_call_when_the_engine_version_differs(tmp_path: Path) -> None:
    sent: list[int] = []
    status, reason, _ = local.run_probe(probe_engine(lambda r: sent.append(1) or answer()(r), version="0.40.24"),
                                        tmp_path / "probe-v1d", {}, [])
    assert status == "aborted" and "0.40.24" in reason and sent == []


@pytest.mark.parametrize("reply", [
    httpx.Response(500, json={"error": "boom"}),
    httpx.Response(302, headers={"location": "http://example.invalid/"}),
    httpx.Response(400, json={"error": "invalid format schema"}),
    httpx.Response(404, json={"error": "model not found"}),
])
def test_probe_stops_at_the_first_non_2xx_response(tmp_path: Path, reply: httpx.Response) -> None:
    sent: list[int] = []

    def chat(request: httpx.Request) -> httpx.Response:
        sent.append(1)
        return reply

    folder = tmp_path / "probe-v2a"
    status, reason, _ = local.run_probe(probe_engine(chat), folder, {}, [])
    record = probe_record(folder)
    assert status == "aborted" and reason and len(sent) == 1
    assert record["status"] == "aborted" and record["abort_reason"] == reason
    assert record["calls"]["A_no_system_schema"]["state"] == "failed"
    assert list(record["calls"]) == ["A_no_system_schema"]


def test_probe_timeout_is_recorded_and_ends_the_sequence(tmp_path: Path) -> None:
    sent: list[int] = []

    def chat(request: httpx.Request) -> httpx.Response:
        sent.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    folder = tmp_path / "probe-v2b"
    status, reason, _ = local.run_probe(probe_engine(chat), folder, {}, [])
    call = probe_record(folder)["calls"]["A_no_system_schema"]
    assert status == "aborted" and "did not respond in time" in reason and len(sent) == 1
    assert call["state"] == "failed" and "did not respond in time" in call["error"]
    assert "latency_seconds" in call


def test_probe_record_is_written_before_and_after_every_call(tmp_path: Path) -> None:
    folder = tmp_path / "probe-v2c"
    seen: list[tuple[str, dict]] = []

    def chat(request: httpx.Request) -> httpx.Response:
        record = probe_record(folder)
        seen.append((record["status"], {k: v["state"] for k, v in record["calls"].items()}))
        return answer()(request)

    local.run_probe(probe_engine(chat), folder, {}, [])
    assert seen == [
        ("running", {"A_no_system_schema": "sent"}),
        ("running", {"A_no_system_schema": "answered", "B_default_system_schema": "sent"}),
        ("running", {"A_no_system_schema": "answered", "B_default_system_schema": "answered",
                     "C_default_system_no_format": "sent"}),
    ]
    final = probe_record(folder)
    assert final["status"] == "completed" and final["finished_at_utc"] and final["elapsed_seconds"] is not None


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), RuntimeError("unexpected")])
def test_probe_keeps_partial_evidence_on_interrupt_or_any_exception(tmp_path: Path, failure: BaseException) -> None:
    calls = {"n": 0}

    def chat(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:
            raise failure
        return answer()(request)

    folder = tmp_path / "probe-v2d"
    status, reason, findings = local.run_probe(probe_engine(chat), folder, {}, [])
    record = probe_record(folder)
    assert status == record["status"] == "aborted" and reason == record["abort_reason"]
    assert record["calls"]["A_no_system_schema"]["state"] == "answered"
    assert record["calls"]["B_default_system_schema"]["state"] == "failed"
    assert "C_default_system_no_format" not in record["calls"]
    assert findings["explicit_system_replaces_default"] is None  # B never answered: not established


def test_probe_keeps_the_raw_answers_and_telemetry_needed_for_review(tmp_path: Path) -> None:
    # V-4: stage 3B decides from the raw per-call input totals, not from the summary flags alone.
    def chat(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = 90 if not any(m["role"] == "system" for m in body["messages"]) else 120
        return answer(prompt=prompt)(request)

    folder = tmp_path / "probe-v4"
    _, _, findings = local.run_probe(probe_engine(chat), folder, {}, [])
    calls = probe_record(folder)["calls"]
    for name in ("A_no_system_schema", "B_default_system_schema", "C_default_system_no_format"):
        assert calls[name]["content"] == '{"word": "apple"}' and calls[name]["done_reason"] == "stop"
        assert {"prompt_eval_count", "prompt_eval_cached_count", "eval_count"} <= set(calls[name]["telemetry"])
        assert calls[name]["request"]["messages"]
    assert findings["input_token_totals"] == {"A": 90, "B": 120, "C": 120}
    assert findings["explicit_system_replaces_default"] is False  # A below B: needs the raw totals to interpret


def test_probe_does_not_add_cached_tokens_to_the_input_totals(tmp_path: Path) -> None:
    # S3A-1, the real stage-3A pattern: every prompt totals 44; after A, 43 of them are cached.
    sent = {"n": 0}

    def chat(request: httpx.Request) -> httpx.Response:
        sent["n"] += 1
        return httpx.Response(200, json={"model": MODEL, "done_reason": "stop", "prompt_eval_count": 44,
                                         "prompt_eval_cached_count": 0 if sent["n"] == 1 else 43, "eval_count": 10,
                                         "message": {"content": '{"word": "apple"}'}})

    folder = tmp_path / "probe-s3a1"
    status, _, findings = local.run_probe(probe_engine(chat), folder, {}, [])
    assert status == "completed"
    assert findings["input_token_totals"] == {"A": 44, "B": 44, "C": 44}
    assert findings["cached_input_tokens"] == {"A": 0, "B": 43, "C": 43}
    assert findings["explicit_system_replaces_default"] is True
    assert findings["input_total_includes_cached"] is True
    assert probe_record(folder)["findings"] == findings


def test_start_and_finish_are_recorded_separately_with_monotonic_elapsed(tmp_path: Path, monkeypatch) -> None:
    stamps = iter(["2026-12-19T10:00:00+00:00", "2026-12-19T10:07:30+00:00"])
    monkeypatch.setattr(local, "utc_now", lambda: next(stamps))
    _, _, manifest, records = run(tmp_path, FakeEngine(), ["core-003", "refuse-002"])
    assert manifest["started_at_utc"] == "2026-12-19T10:00:00+00:00"
    assert manifest["finished_at_utc"] == "2026-12-19T10:07:30+00:00"
    assert manifest["local_inference"]["network_isolation"]["attested_at_utc"] == manifest["started_at_utc"]
    call_time = sum(c["latency_seconds"] for r in records for c in r["calls"])
    assert manifest["elapsed_seconds"] > 0 and manifest["elapsed_seconds"] >= call_time


def test_local_manifest_carries_no_anthropic_only_settings(tmp_path: Path) -> None:
    _, _, manifest, _ = run(tmp_path, FakeEngine(), ["core-003"])
    settings = json.dumps(manifest["models"]) + json.dumps(manifest["local_inference"])
    for name in ("anthropic_model", "ai_effort", "ai_max_tokens", "ai_timeout_seconds"):
        assert name not in settings
    assert "sdk_max_retries" not in manifest and manifest["pricing"] is None and manifest["budget"] is None
    assert set(manifest["models"]["qwen2.5-coder:3b"]) == set(local.PIPELINE_SETTINGS)


# --------------------------------------------------------------------------- Stage 2 gaps (G-1, G-2, G-4)


def test_observed_settings_are_the_engines_not_the_requested_ones(tmp_path: Path) -> None:
    # G-1: the observed block must carry what /api/ps reported, which here differs from anything requested.
    ps = {"size": 2_345_678_901, "size_vram": 1_234_567, "expires_at": "2026-12-21T09:30:00Z"}
    _, _, manifest, _ = run(tmp_path, FakeEngine(ps=ps), ["core-003"])
    assert manifest["local_inference"]["observed"] == {"context_length": 8192, **ps}
    assert manifest["local_inference"]["requested"]["options"]["num_ctx"] == 8192


def test_preflight_refuses_a_holdout_item(monkeypatch) -> None:
    # G-2: P-9 is evaluated inside preflight, not only by item selection.
    all_passing(monkeypatch)
    splits = assign_splits(ITEMS)
    held = next(i for i in ITEMS if splits[i.id] == "holdout")
    result = local.preflight(FakeEngine().engine(), "acceptance", [BY_ID["core-003"], held], True, PROFILE)
    p9 = [c for c in result.checks if c.id == "P-9"]
    assert len(p9) == 1 and not p9[0].passed and held.id in p9[0].detail and not result.passed


def test_probe_preflight_is_p1_to_p8_and_cannot_start_an_official_run(tmp_path: Path, monkeypatch) -> None:
    # G-4: the probe's reduced checklist, and proof that it cannot be reused for an official run.
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_dev_only", lambda items: pytest.fail("P-9 is not part of the probe checklist"))
    monkeypatch.setattr(lc, "check_capabilities", lambda profile, repo: pytest.fail("P-10 is not part of it either"))
    result = local.preflight(FakeEngine().engine(), "probe", [], True, None)
    assert [c.id for c in result.checks] == [f"P-{n}" for n in range(1, 9)] and result.passed
    run_dir = tmp_path / "results" / "run-x"
    with pytest.raises(local.LocalAbort, match="P-1…P-10"):
        local.run_stage(FakeEngine().engine(), "acceptance", [BY_ID["core-003"]], run_dir, Deadline(None), PROFILE,
                        {}, result.checks)
    assert not run_dir.exists()


def test_main_probe_stage_runs_only_the_probe(tmp_path: Path, monkeypatch, capsys) -> None:
    # G-4: dispatch after a passing preflight; an aborted probe exits non-zero.
    all_passing(monkeypatch)
    assert local.main(["--stage", "probe", "--network-disconnected", "--results-dir", str(tmp_path)],
                      engine=probe_engine(answer())) == 0
    folders = list(tmp_path.iterdir())
    assert len(folders) == 1 and folders[0].name.startswith("probe-")
    assert [f.name for f in folders[0].iterdir()] == ["probe.json"]
    assert local.main(["--stage", "probe", "--network-disconnected", "--results-dir", str(tmp_path / "b")],
                      engine=probe_engine(answer(model="qwen2.5-coder:7b"))) == 1
    assert "aborted" in capsys.readouterr().out


def test_main_official_stage_exit_code_follows_the_run_status(tmp_path: Path, monkeypatch) -> None:
    # G-4: a completed run exits 0, an aborted one 1 (never a misleading success).
    all_passing(monkeypatch)
    monkeypatch.setattr(lc, "check_capabilities", lambda profile, repo: lc.Check("P-10", True, "ok"))
    monkeypatch.setattr(local, "select", lambda stage: [BY_ID["core-003"]])
    assert local.main(["--stage", "acceptance", "--network-disconnected", "--results-dir", str(tmp_path / "a")],
                      engine=FakeEngine().engine(), profile=PROFILE) == 0
    manifest = json.loads(next((tmp_path / "a").glob("*/manifest.json")).read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert local.main(["--stage", "acceptance", "--network-disconnected", "--results-dir", str(tmp_path / "b")],
                      engine=FakeEngine(served="qwen2.5-coder:7b").engine(), profile=PROFILE) == 1


def test_final_running_model_check_failure_aborts_the_run(tmp_path: Path) -> None:
    # G-4: R-2 at the end of the run (the second /api/ps read) is enforced, not only after the first call.
    fake = FakeEngine(ps_fault={2: httpx.Response(200, json={"models": []})})
    status, reason, manifest, records = run(tmp_path, fake, ["core-003"])
    assert fake.ps_calls == 2
    assert status == manifest["status"] == "aborted" and "R-2" in reason
    assert len(records) == 1


def test_unreadable_running_model_list_aborts_the_run(tmp_path: Path) -> None:
    # G-4: /api/ps failing is an abort, never a silent "observed: None".
    fake = FakeEngine(ps_fault={1: httpx.Response(500, json={"error": "boom"})})
    status, reason, _, records = run(tmp_path, fake, ["core-003", "dom2-001"])
    assert status == "aborted" and "could not be read" in reason
    assert [r["item_id"] for r in records] == ["core-003", "dom2-001"]


def test_stage_deadlines() -> None:
    # Dev raised from 240 to 300 min after the stage-3C recalibration (pessimistic 3 h 20 min); acceptance unchanged.
    assert local.DEADLINE_MINUTES == {"probe": 10, "acceptance": 30, "dev": 300}
