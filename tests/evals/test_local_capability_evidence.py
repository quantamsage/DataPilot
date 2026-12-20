"""P-10 against recorded probe evidence (V-3). Fixtures only: no profile is pinned, no engine is contacted.

The evidence is produced by the real ``run_probe`` against a fake engine, committed into a
temporary repository the way stage 3B would, and then altered one way at a time.
"""

import dataclasses
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from evals import local
from evals import local_checks as lc
from evals.local_context import SerializationProfile
from evals.local_provider import (
    ENGINE_VERSION,
    MODEL,
    MODEL_DIGEST,
    LocalEngine,
    make_client,
)

PROBE_ID = "probe-20261221T100000Z-abc123"
CLEAN = {"commit": "a" * 40, "dirty": False, "untracked": [], "dirty_including_untracked": False}
CONTENT = {"sha256": "c" * 64, "files": 1, "scope": ["app", "evals", "requirements.txt"]}


def fake_engine(cached_after_first: int = 43) -> LocalEngine:
    """Answers like the real stage-3A probe: every prompt totals 44 tokens; after the first call,
    43 of them come from the prompt cache (S3A-1: the total includes the cached part)."""
    chats = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": ENGINE_VERSION})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST,
                                                         "context_length": 8192}]})
        chats["n"] += 1
        return httpx.Response(200, json={"model": MODEL, "done_reason": "stop", "prompt_eval_count": 44,
                                         "prompt_eval_cached_count": 0 if chats["n"] == 1 else cached_after_first,
                                         "eval_count": 6, "message": {"content": '{"word": "apple"}'}})

    return LocalEngine(make_client(httpx.MockTransport(handler)))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, SerializationProfile]:
    """A completed probe, its record committed under evals/capability/, and the profile that matches it."""
    monkeypatch.setattr(local, "git_state", lambda repo=None: dict(CLEAN))
    monkeypatch.setattr(local, "content_fingerprint", lambda repo=None: dict(CONTENT))
    folder = tmp_path / "results" / PROBE_ID
    checks = [lc.Check(i, True, "ok") for i in lc.PROBE_CHECK_IDS]
    status, _, findings = local.run_probe(fake_engine(), folder, {"operator_attested": True}, checks)
    assert status == "completed"
    repo = tmp_path / "repo"
    evidence = repo / lc.CAPABILITY_EVIDENCE_DIR / f"{PROBE_ID}.json"
    evidence.parent.mkdir(parents=True)
    shutil.copyfile(folder / "probe.json", evidence)
    profile = SerializationProfile(
        PROBE_ID, schema_format_supported=findings["schema_format_supported"],
        explicit_system_replaces_default=findings["explicit_system_replaces_default"],
        schema_format_inserts_prompt_text=findings["schema_format_inserts_prompt_text"],
        input_total_includes_cached=findings["input_total_includes_cached"],
        evidence_sha256=sha256(evidence), engine_version=ENGINE_VERSION, model=MODEL, model_digest=MODEL_DIGEST)
    return repo, profile


def rewrite(repo: Path, profile: SerializationProfile, change: Callable[[dict], None]) -> SerializationProfile:
    """Alter the committed evidence and re-pin its hash, so only the content disagrees."""
    evidence = repo / lc.CAPABILITY_EVIDENCE_DIR / f"{profile.probe_run_id}.json"
    record = json.loads(evidence.read_text(encoding="utf-8"))
    change(record)
    evidence.write_text(json.dumps(record), encoding="utf-8")
    return dataclasses.replace(profile, evidence_sha256=sha256(evidence))


def fails(repo: Path, profile: SerializationProfile, words: str) -> None:
    check = lc.check_capabilities(profile, repo)
    assert check.id == "P-10" and not check.passed
    assert words in check.detail, check.detail


def test_consistent_evidence_passes(pinned) -> None:
    repo, profile = pinned
    check = lc.check_capabilities(profile, repo)
    assert check.passed, check.detail
    assert "'schema'" in check.detail and PROBE_ID in check.detail


def test_missing_evidence_fails_closed(pinned) -> None:
    repo, profile = pinned
    (repo / lc.CAPABILITY_EVIDENCE_DIR / f"{PROBE_ID}.json").unlink()
    fails(repo, profile, "missing")


def test_profile_without_evidence_fields_fails_closed(pinned) -> None:
    repo, profile = pinned
    fails(repo, dataclasses.replace(profile, evidence_sha256=None), "no evidence hash")
    fails(repo, dataclasses.replace(profile, engine_version=None, model=None, model_digest=None), "not the pinned")


def test_evidence_hash_mismatch_fails_closed(pinned) -> None:
    repo, profile = pinned
    evidence = repo / lc.CAPABILITY_EVIDENCE_DIR / f"{PROBE_ID}.json"
    evidence.write_bytes(evidence.read_bytes() + b" ")
    fails(repo, profile, "does not match the hash")


@pytest.mark.parametrize("text", ["not json", "[]", '{"mode": "local:probe"}',
                                  '{"identity": {"observed": {}}, "checks": [], "calls": {}}'])
def test_malformed_evidence_fails_closed(pinned, text: str) -> None:
    repo, profile = pinned
    evidence = repo / lc.CAPABILITY_EVIDENCE_DIR / f"{PROBE_ID}.json"
    evidence.write_text(text, encoding="utf-8")
    fails(repo, dataclasses.replace(profile, evidence_sha256=sha256(evidence)), "malformed")


@pytest.mark.parametrize("probe_id", ["probe-../escape", "../probe-x", "probe-a/b", "other-x"])
def test_probe_id_cannot_point_outside_the_evidence_folder(pinned, probe_id: str) -> None:
    repo, profile = pinned
    fails(repo, dataclasses.replace(profile, probe_run_id=probe_id), "not a plain probe id")


@pytest.mark.parametrize(("field", "value"), [("engine_version", "0.40.24"), ("model", "qwen2.5-coder:7b"),
                                              ("model_digest", "0" * 64), ("template_digest", "1" * 64)])
def test_profile_identity_must_be_the_pinned_one(pinned, field: str, value: str) -> None:
    repo, profile = pinned
    fails(repo, dataclasses.replace(profile, **{field: value}), "not the pinned")


@pytest.mark.parametrize(("change", "words"), [
    (lambda r: r["identity"]["observed"].update(engine_version="0.40.24"), "engine version"),
    (lambda r: r["identity"]["observed"]["served_models"].update(B_default_system_schema="qwen2.5-coder:7b"),
     "answering every probe call"),
    (lambda r: r["identity"]["observed"]["served_models"].pop("C_default_system_no_format"),
     "answering every probe call"),
    (lambda r: r["identity"]["observed"]["loaded"][0].update(digest="0" * 64), "model and digest loaded"),
    (lambda r: r["identity"]["observed"].update(loaded=None), "model and digest loaded"),
    (lambda r: r.update(status="aborted"), "status"),
    (lambda r: r.update(run_id="probe-other"), "run_id"),
    (lambda r: r["checks"][5].update(passed=False), "preflight check"),
    (lambda r: r.update(checks=r["checks"][:3]), "preflight check"),
])
def test_evidence_disagreeing_with_the_profile_fails_closed(pinned, change, words: str) -> None:
    repo, profile = pinned
    fails(repo, rewrite(repo, profile, change), words)


@pytest.mark.parametrize("claim", ["schema_format_supported", "explicit_system_replaces_default",
                                   "schema_format_inserts_prompt_text", "input_total_includes_cached"])
def test_profile_cannot_claim_what_the_evidence_does_not_show(pinned, claim: str) -> None:
    repo, profile = pinned
    fails(repo, dataclasses.replace(profile, **{claim: not getattr(profile, claim)}), claim)


def test_capabilities_are_recomputed_from_the_raw_calls_not_the_recorded_flags(pinned) -> None:
    repo, profile = pinned

    def ignore_schema(record: dict) -> None:  # raw answer no longer follows the schema; summary flag untouched
        record["calls"]["A_no_system_schema"]["content"] = '{"other": 1}'

    fails(repo, rewrite(repo, profile, ignore_schema), "schema_format_supported")


def test_an_unestablished_finding_cannot_be_pinned(pinned) -> None:
    repo, profile = pinned

    def no_telemetry(record: dict) -> None:
        record["calls"]["B_default_system_schema"]["telemetry"] = {}

    fails(repo, rewrite(repo, profile, no_telemetry), "explicit_system_replaces_default")


def test_input_total_basis_must_be_shown_by_the_evidence(pinned) -> None:
    # S3A-1: "the total includes cached tokens" is inferred from B and C reporting cached = total - 1.
    repo, profile = pinned
    assert profile.input_total_includes_cached is True and lc.check_capabilities(profile, repo).passed
    fails(repo, dataclasses.replace(profile, input_total_includes_cached=None), "input_total_includes_cached")
    fails(repo, dataclasses.replace(profile, input_total_includes_cached=False), "input_total_includes_cached")

    def nothing_cached(record: dict) -> None:
        for name in ("B_default_system_schema", "C_default_system_no_format"):
            record["calls"][name]["telemetry"]["prompt_eval_cached_count"] = 0

    fails(repo, rewrite(repo, profile, nothing_cached), "input_total_includes_cached")


def test_old_double_counting_would_have_contradicted_the_evidence(pinned) -> None:
    # The stage-3A record pattern (44/0, 44/43, 44/43) shows equal totals for A and B, so a profile
    # saying an explicit system message does not replace the default is rejected.
    repo, profile = pinned
    assert profile.explicit_system_replaces_default is True
    fails(repo, dataclasses.replace(profile, explicit_system_replaces_default=False),
          "explicit_system_replaces_default")
