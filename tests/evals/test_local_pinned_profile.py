"""Stage 3B: the pinned capability profile against the real, committed probe evidence.

The record ``evals/capability/probe-20261220T081323Z-e52fcd.json`` is the stage-3A probe
record, copied byte for byte. These tests read it; no engine is contacted.
"""

import dataclasses
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from evals import local_checks as lc
from evals.local_context import (
    ESTABLISHED_PROFILE,
    SerializationProfile,
    probe_findings,
)
from evals.local_provider import ENGINE_VERSION, MODEL, MODEL_DIGEST
from evals.manifest import REPO

PROFILE: SerializationProfile = ESTABLISHED_PROFILE  # type: ignore[assignment]
EVIDENCE = REPO / lc.CAPABILITY_EVIDENCE_DIR / "probe-20261220T081323Z-e52fcd.json"


def test_profile_is_pinned_to_the_committed_evidence() -> None:
    assert PROFILE is not None
    assert lc.evidence_path(REPO, PROFILE.probe_run_id) == EVIDENCE
    assert hashlib.sha256(EVIDENCE.read_bytes()).hexdigest() == PROFILE.evidence_sha256
    assert (PROFILE.engine_version, PROFILE.model, PROFILE.model_digest) == (ENGINE_VERSION, MODEL, MODEL_DIGEST)


def test_p10_passes_with_the_pinned_profile() -> None:
    check = lc.check_capabilities(PROFILE, REPO)
    assert check.passed, check.detail
    assert "'schema'" in check.detail and PROFILE.probe_run_id in check.detail


def test_every_pinned_capability_is_recomputed_from_the_raw_calls() -> None:
    record = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    findings = probe_findings(record["calls"])
    for name in ("schema_format_supported", "explicit_system_replaces_default", "schema_format_inserts_prompt_text",
                 "input_total_includes_cached"):
        assert findings[name] == getattr(PROFILE, name), name
    assert findings["input_token_totals"] == {"A": 44, "B": 44, "C": 44}
    assert findings["cached_input_tokens"] == {"A": 0, "B": 43, "C": 43}


def test_committed_evidence_holds_no_local_identifiers() -> None:
    text = EVIDENCE.read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:[\\/]|\\\\|/Users/|/home/", text)  # no absolute paths
    assert not re.search(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b", text)  # no MAC address
    assert set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)) <= {"127.0.0.1"}  # loopback only


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """A repository holding only a copy of the committed evidence."""
    target = tmp_path / lc.CAPABILITY_EVIDENCE_DIR / EVIDENCE.name
    target.parent.mkdir(parents=True)
    shutil.copyfile(EVIDENCE, target)
    assert lc.check_capabilities(PROFILE, tmp_path).passed
    return tmp_path


def rejected(profile: SerializationProfile, repo: Path, words: str) -> None:
    check = lc.check_capabilities(profile, repo)
    assert not check.passed and words in check.detail, check.detail


def test_p10_rejects_a_missing_record(copy: Path) -> None:
    (copy / lc.CAPABILITY_EVIDENCE_DIR / EVIDENCE.name).unlink()
    rejected(PROFILE, copy, "missing")


def test_p10_rejects_a_hash_mismatch(copy: Path) -> None:
    target = copy / lc.CAPABILITY_EVIDENCE_DIR / EVIDENCE.name
    target.write_bytes(target.read_bytes().replace(b"\r\n", b"\n"))  # e.g. line endings converted on checkout
    rejected(PROFILE, copy, "does not match the hash")
    rejected(dataclasses.replace(PROFILE, evidence_sha256="0" * 64), REPO, "does not match the hash")


@pytest.mark.parametrize(("field", "value"), [("engine_version", "0.40.25"), ("model_digest", "0" * 64)])
def test_p10_rejects_another_engine_version_or_model_digest(field: str, value: str) -> None:
    rejected(dataclasses.replace(PROFILE, **{field: value}), REPO, "not the pinned")


@pytest.mark.parametrize("claim", ["schema_format_supported", "explicit_system_replaces_default",
                                   "schema_format_inserts_prompt_text", "input_total_includes_cached"])
def test_p10_rejects_a_capability_the_evidence_does_not_show(claim: str) -> None:
    rejected(dataclasses.replace(PROFILE, **{claim: not getattr(PROFILE, claim)}), REPO, claim)
