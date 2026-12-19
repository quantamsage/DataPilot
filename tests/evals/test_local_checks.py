"""Fail-closed local preflight and runtime checks. Mock transport and fake command runners only."""

import hashlib
import json
import sys
from pathlib import Path

import httpx
import pytest

from evals import local_checks as lc
from evals.benchmark import assign_splits, load_items
from evals.local_context import SerializationProfile
from evals.local_provider import (
    MODEL,
    MODEL_DIGEST,
    LocalAbort,
    LocalEngine,
    make_client,
)

ITEMS = load_items()
SPLITS = assign_splits(ITEMS)
DEV = [i for i in ITEMS if SPLITS[i.id] == "dev"]
HOLDOUT = [i for i in ITEMS if SPLITS[i.id] == "holdout"]
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows system queries")


def engine_with(**routes) -> LocalEngine:
    def handler(request: httpx.Request) -> httpx.Response:
        reply = routes.get(request.url.path)
        if reply is None:
            return httpx.Response(404, json={"error": "not found"})
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    return LocalEngine(make_client(httpx.MockTransport(handler)))


def tag(**overrides) -> dict:
    entry = {"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST, "size": 1929903072,
             "details": {"format": "gguf", "family": "qwen2", "parameter_size": "3.1B", "quantization_level": "Q4_K_M"}}
    entry.update(overrides)
    return {k: v for k, v in entry.items() if v is not ...}


def runner_for(**outputs):
    """A fake command runner keyed by the first distinctive word of the command."""
    def run(argv: list[str]) -> str:
        text = " ".join(argv)
        for key, value in outputs.items():
            if key in text:
                if isinstance(value, Exception):
                    raise value
                return value
        raise RuntimeError("unexpected command")
    return run


# --------------------------------------------------------------------------- P-2 version

def test_engine_version_matches_on_both_sides() -> None:
    engine = engine_with(**{"/api/version": {"version": "0.40.23"}})
    check = lc.check_engine_version(engine, runner_for(**{"--version": "ollama version is 0.40.23\n"}))
    assert check.passed and check.id == "P-2"


@pytest.mark.parametrize(("api", "cli"), [
    ("0.40.24", "ollama version is 0.40.24"),          # the staged update installed
    ("0.40.23", "ollama version is 0.40.24"),          # client and service differ
    ("0.40.23", "Warning: client version is 0.40.24\nollama version is 0.40.23"),
])
def test_engine_version_change_fails_closed(api: str, cli: str) -> None:
    engine = engine_with(**{"/api/version": {"version": api}})
    check = lc.check_engine_version(engine, runner_for(**{"--version": cli}))
    assert not check.passed and "Re-pinning needs approval" in check.detail


def test_engine_unreachable_fails_closed() -> None:
    engine = engine_with()
    assert not lc.check_engine_version(engine, runner_for(**{"--version": "ollama version is 0.40.23"})).passed


# --------------------------------------------------------------------------- P-3 listed model

def test_listed_model_with_pinned_identity_passes() -> None:
    assert lc.check_listed_model(engine_with(**{"/api/tags": {"models": [tag()]}})).passed
    prefixed = tag(digest="sha256:" + MODEL_DIGEST)
    assert lc.check_listed_model(engine_with(**{"/api/tags": {"models": [prefixed]}})).passed


@pytest.mark.parametrize("models", [
    [],
    [tag(), tag()],
    [tag(digest="0" * 64)],
    [tag(remote_host="https://ollama.com:443")],
    [tag(remote_model="qwen2.5-coder:3b")],
    [tag(details={"format": "gguf", "family": "qwen2", "parameter_size": "3.1B", "quantization_level": "Q8_0"})],
])
def test_listed_model_problems_fail_closed(models: list) -> None:
    assert not lc.check_listed_model(engine_with(**{"/api/tags": {"models": models}})).passed


# --------------------------------------------------------------------------- P-4 model files

@pytest.fixture
def model_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small stand-in for the models folder, with the pins pointed at it."""
    root = tmp_path / "models"
    (root / "blobs").mkdir(parents=True)
    pinned = {}
    layers = []
    for n, media in enumerate(["application/vnd.ollama.image.model", "application/vnd.ollama.image.template"]):
        data = f"blob {n}".encode()
        digest = hashlib.sha256(data).hexdigest()
        (root / "blobs" / f"sha256-{digest}").write_bytes(data)
        pinned[digest] = (media, len(data))
        layers.append({"mediaType": media, "digest": f"sha256:{digest}", "size": len(data)})
    config_data = b"config"
    config_digest = hashlib.sha256(config_data).hexdigest()
    (root / "blobs" / f"sha256-{config_digest}").write_bytes(config_data)
    pinned[config_digest] = ("application/vnd.docker.container.image.v1+json", len(config_data))
    manifest = json.dumps({"schemaVersion": 2, "config": {"mediaType": pinned[config_digest][0],
                                                          "digest": f"sha256:{config_digest}", "size": 6},
                           "layers": layers}).encode()
    (root / lc.MODEL_MANIFEST).parent.mkdir(parents=True)
    (root / lc.MODEL_MANIFEST).write_bytes(manifest)
    monkeypatch.setattr(lc, "PINNED_FILES", pinned)
    monkeypatch.setattr(lc, "MODEL_MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
    return root


def test_model_files_rehashed_and_matching(model_root: Path) -> None:
    check = lc.check_model_files(model_root)
    assert check.passed, check.detail
    assert str(model_root) not in check.detail  # no paths recorded


def test_a_changed_weights_file_fails(model_root: Path) -> None:
    blob = next(p for p in (model_root / "blobs").iterdir() if p.read_bytes() == b"blob 0")
    blob.write_bytes(b"blob X")  # same size, different content
    check = lc.check_model_files(model_root)
    assert not check.passed and "does not match its digest" in check.detail


def test_a_missing_file_or_changed_manifest_fails(model_root: Path) -> None:
    next((model_root / "blobs").iterdir()).unlink()
    assert not lc.check_model_files(model_root).passed


def test_a_changed_model_manifest_fails(model_root: Path) -> None:
    path = model_root / lc.MODEL_MANIFEST
    path.write_bytes(path.read_bytes() + b" ")
    assert "differs from the pinned" in lc.check_model_files(model_root).detail


def test_the_real_pins_cover_every_layer_of_the_installed_model() -> None:
    media = sorted(m for m, _ in lc.PINNED_FILES.values())
    assert media == sorted([
        "application/vnd.docker.container.image.v1+json", "application/vnd.ollama.image.model",
        "application/vnd.ollama.image.system", "application/vnd.ollama.image.template",
        "application/vnd.ollama.image.license", "application/vnd.docker.distribution.manifest.v2+json"])
    assert MODEL_DIGEST in lc.PINNED_FILES  # the listed ID's full digest is one of the pinned files


# --------------------------------------------------------------------------- P-5 listener, P-6 isolation

@windows_only
def test_listener_must_be_ollama() -> None:
    assert lc.check_listener(runner_for(**{"Get-NetTCPConnection": "ollama\r\n"})).passed
    assert not lc.check_listener(runner_for(**{"Get-NetTCPConnection": "python\r\n"})).passed
    assert not lc.check_listener(runner_for(**{"Get-NetTCPConnection": RuntimeError("none")})).passed


def adapters(*rows: tuple[str, bool]) -> str:
    return json.dumps([{"status": s, "hardware": h} for s, h in rows])


@windows_only
def test_isolation_needs_attestation_and_no_physical_adapter_up() -> None:
    down = runner_for(**{"Get-NetAdapter": adapters(("Disconnected", True), ("Up", False), ("Disabled", True))})
    check, record = lc.check_network_isolation(True, down)
    assert check.passed
    assert record["operator_attested"] is True
    assert record["system_reported"] == {"physical": {"Disconnected": 1, "Disabled": 1}, "virtual": {"Up": 1}}
    assert "Neither is independent proof" in record["statement"]


@windows_only
@pytest.mark.parametrize(("attested", "output"), [
    (False, adapters(("Disconnected", True))),                      # no attestation
    (True, adapters(("Up", True), ("Disconnected", True))),        # Wi-Fi still up
    (True, adapters(("Up", False))),                               # no physical adapter observed
    (True, RuntimeError("Get-NetAdapter failed")),                  # state unobservable
    (True, "not json"),
])
def test_isolation_failures(attested: bool, output) -> None:
    check, record = lc.check_network_isolation(attested, runner_for(**{"Get-NetAdapter": output}))
    assert not check.passed
    assert record["operator_attested"] is attested


def test_adapter_records_hold_no_names_or_addresses() -> None:
    summary = lc.adapter_state(runner_for(**{"Get-NetAdapter": adapters(("Up", True))}))
    assert summary == {"physical": {"Up": 1}, "virtual": {}}
    assert "Name" not in lc.ADAPTER_SCRIPT and "MacAddress" not in lc.ADAPTER_SCRIPT


# --------------------------------------------------------------------------- P-7 … P-10

def test_api_key_in_environment_fails() -> None:
    assert lc.check_no_api_key({}).passed
    assert not lc.check_no_api_key({"ANTHROPIC_API_KEY": "x"}).passed
    assert not lc.check_no_api_key({"ANTHROPIC_AUTH_TOKEN": "x"}).passed


@pytest.mark.parametrize(("state", "ok"), [
    ({"commit": "a" * 40, "dirty": False, "untracked": [], "dirty_including_untracked": False}, True),
    ({"commit": "a" * 40, "dirty": False, "untracked": ["x.py"], "dirty_including_untracked": True}, False),
    ({"commit": "a" * 40, "dirty": True, "untracked": [], "dirty_including_untracked": True}, False),
    ({"commit": None, "dirty": None, "untracked": None, "dirty_including_untracked": None}, False),
])
def test_local_runs_need_a_fully_clean_tree(state: dict, ok: bool) -> None:
    assert lc.check_clean_tree(state).passed is ok


def test_holdout_items_are_refused() -> None:
    assert lc.check_dev_only(DEV[:3], ITEMS).passed
    assert not lc.check_dev_only([DEV[0], HOLDOUT[0]], ITEMS).passed
    assert not lc.check_dev_only([], ITEMS).passed


def test_capabilities_must_be_established(tmp_path) -> None:
    assert not lc.check_capabilities(None, tmp_path).passed
    # V-3: a profile alone no longer passes; it must agree with committed probe evidence
    # (tests/evals/test_local_capability_evidence.py has the positive and negative cases).
    unsupported = SerializationProfile("probe-x", True, True, False)
    assert not lc.check_capabilities(unsupported, tmp_path).passed


# --------------------------------------------------------------------------- R-2 running model

def running(**overrides) -> dict:
    entry = {"name": MODEL, "model": MODEL, "digest": MODEL_DIGEST, "context_length": 8192, "size": 3_000_000_000,
             "size_vram": 0, "expires_at": "2026-12-18T20:00:00Z"}
    entry.update(overrides)
    return {"models": [entry]}


def test_running_model_observed_values() -> None:
    observed = lc.check_running_model(engine_with(**{"/api/ps": running()}))
    assert observed == {"context_length": 8192, "size": 3_000_000_000, "size_vram": 0,
                        "expires_at": "2026-12-18T20:00:00Z"}


@pytest.mark.parametrize("ps", [running(context_length=4096), running(digest="0" * 64), {"models": []}])
def test_running_model_problems_abort(ps: dict) -> None:
    with pytest.raises(LocalAbort, match="R-2"):
        lc.check_running_model(engine_with(**{"/api/ps": ps}))


# --------------------------------------------------------------------------- privacy

def test_shareable_check_refuses_private_markers_and_home_paths() -> None:
    lc.assert_shareable('{"processor": "Intel64 Family 6"}', markers=["secret-user"])
    for text in ['{"path": "C:\\\\Users\\\\someone\\\\x"}', "C:\\Users\\someone", "/home/someone/x",
                 '{"operator": "secret-user"}']:
        with pytest.raises(LocalAbort):
            lc.assert_shareable(text, markers=["secret-user"])


def test_private_markers_include_the_home_folder() -> None:
    assert str(Path.home()) in lc.private_markers()


def test_hardware_summary_has_no_identifiers() -> None:
    info = lc.hardware()
    assert set(info) == {"processor", "logical_cpus", "total_ram_bytes"}
    lc.assert_shareable(json.dumps(info))


def test_unreadable_running_model_list_aborts() -> None:
    # G-4: an HTTP error or a non-JSON reply from /api/ps raises LocalAbort (R-2 fails closed).
    for reply in (httpx.Response(500, json={"error": "boom"}), httpx.Response(200, text="not json")):
        with pytest.raises(LocalAbort, match="could not be read"):
            lc.check_running_model(engine_with(**{"/api/ps": reply}))
