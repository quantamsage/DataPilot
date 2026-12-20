"""Fail-closed checks for official local runs (L1 addendum §D.1–§D.3).

Preflight checks (P-*) run before anything else. One failure prevents the run: no
run folder is created. Runtime checks (R-*) run during the run, and a failure raises
``LocalAbort``, which ends the run while keeping its partial evidence. R-1, R-3 and
R-4 sit in ``evals.local_provider``; R-7 is the existing infrastructure-abort rule.

Everything recorded here is privacy-safe:

* no usernames, host names, absolute paths, adapter names or hardware addresses;
* model files are identified by digest;
* network adapters only by type and status;
* the listening process only by name.

The system queries are fixed, read-only PowerShell commands, run without a shell.
"""

import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.benchmark import Item, assign_splits, load_items
from evals.local_context import TEMPLATE_DIGEST, SerializationProfile, probe_findings
from evals.local_provider import (
    ENGINE_VERSION,
    MODEL,
    MODEL_DIGEST,
    OPTIONS,
    LocalAbort,
    LocalEngine,
)

# Pinned local model files (from the model manifest, 18 Dec 2026). Digest -> (media type, size).
MODEL_MANIFEST = Path("manifests/registry.ollama.ai/library/qwen2.5-coder/3b")
MODEL_MANIFEST_SHA256 = "ce40a49b0aa2b3b607d26a603e0f2db06a256cecbc9cca7adf893ae11a80275a"
PINNED_FILES: dict[str, tuple[str, int]] = {
    "bb967eff3bda079d4ee62c09c5ef0b2e71a6a75934a4c92a13c755fcfd655703": ("application/vnd.docker.container.image.v1+json", 487),
    "4a188102020e9c9530b687fd6400f775c45e90a0d7baafe65bd0a36963fbb7ba": ("application/vnd.ollama.image.model", 1929903072),
    "66b9ea09bd5b7099cbb4fc820f31b575c0366fa439b08245566692c6784e281e": ("application/vnd.ollama.image.system", 68),
    "1e65450c30670713aa47fe23e8b9662bdf4065e81cc8e3cbfaa98924fcc0d320": ("application/vnd.ollama.image.template", 1615),
    "45fc3ea7579acf3021044fc8c4c5dd5969ebc3ca2a68219b5075662cc949a4f1": ("application/vnd.ollama.image.license", 7384),
    "f72c60cabf6237b07f6e632b2c48d533cef25eda2efbd34bed21c5e9c01e6225": ("application/vnd.docker.distribution.manifest.v2+json", 857),
}
PINNED_DETAILS = {"format": "gguf", "family": "qwen2", "parameter_size": "3.1B", "quantization_level": "Q4_K_M"}
LISTENER_PROCESS = "ollama"
# P-10 evidence: a reviewed probe record is committed here when its profile is pinned (stage 3B).
CAPABILITY_EVIDENCE_DIR = Path("evals/capability")
PROBE_ID = re.compile(r"probe-[A-Za-z0-9-]{1,64}")
PROBE_CHECK_IDS = tuple(f"P-{n}" for n in range(1, 9))  # the probe's reduced preflight
PROBE_CALL_NAMES = ("A_no_system_schema", "B_default_system_schema", "C_default_system_no_format")
HASH_CHUNK = 1 << 20

LISTENER_SCRIPT = (
    "$c = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort 11434 -State Listen -ErrorAction Stop "
    "| Select-Object -First 1; (Get-Process -Id $c.OwningProcess -ErrorAction Stop).ProcessName"
)
ADAPTER_SCRIPT = (
    "Get-NetAdapter -IncludeHidden -ErrorAction Stop | Select-Object @{n='status';e={[string]$_.Status}}, "
    "@{n='hardware';e={[bool]$_.HardwareInterface}} | ConvertTo-Json -Compress"
)

ISOLATION_STATEMENT = ("network disconnected (operator-attested; physical adapters system-reported down). "
                       "Neither is independent proof of network isolation.")

Runner = Callable[[list[str]], str]


@dataclass
class Check:
    id: str
    passed: bool
    detail: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class PreflightFailed(Exception):
    def __init__(self, checks: list[Check]) -> None:
        failed = [c for c in checks if not c.passed]
        super().__init__("; ".join(f"{c.id}: {c.detail}" for c in failed))
        self.checks = checks


def run_command(argv: list[str]) -> str:
    """Run a fixed command without a shell; raise RuntimeError if it fails."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"{argv[0]} could not be run") from exc
    if done.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited with status {done.returncode}")
    return done.stdout


def powershell(script: str) -> list[str]:
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def models_dir() -> Path:
    return Path.home() / ".ollama" / "models"


# --------------------------------------------------------------------------- preflight


def check_engine_version(engine: LocalEngine, runner: Runner = run_command) -> Check:
    """P-2: the service and the command line both report the pinned engine version."""
    try:
        api = engine.version().get("version")
        cli = runner(["ollama", "--version"])
    except Exception as exc:  # noqa: BLE001 - any failure here means "not established"
        return Check("P-2", False, f"engine version could not be read ({type(exc).__name__})")
    cli_versions = set(re.findall(r"\d+\.\d+\.\d+", cli))
    if api != ENGINE_VERSION or cli_versions != {ENGINE_VERSION}:
        return Check("P-2", False, f"engine version is {api!r} (service) / {sorted(cli_versions)} (command line); "
                                   f"pinned {ENGINE_VERSION}. Re-pinning needs approval")
    return Check("P-2", True, f"engine {ENGINE_VERSION} (service and command line)")


def check_listed_model(engine: LocalEngine) -> Check:
    """P-3: the model is listed with the pinned digest and details, and is not marked remote."""
    try:
        models = engine.tags().get("models")
    except Exception as exc:  # noqa: BLE001 - any failure here means "not established"
        return Check("P-3", False, f"model list could not be read ({type(exc).__name__})")
    entries = [m for m in models or [] if isinstance(m, dict) and (m.get("name") == MODEL or m.get("model") == MODEL)]
    if len(entries) != 1:
        return Check("P-3", False, f"expected exactly one listed {MODEL}, found {len(entries)}")
    entry = entries[0]
    digest = str(entry.get("digest", "")).removeprefix("sha256:")
    if digest != MODEL_DIGEST:
        return Check("P-3", False, f"listed digest {digest[:12]}… differs from the pinned {MODEL_DIGEST[:12]}…")
    if "remote_model" in entry or "remote_host" in entry:
        return Check("P-3", False, "the model is marked as remote")
    details = entry.get("details") or {}
    wrong = {k: details.get(k) for k, v in PINNED_DETAILS.items() if details.get(k) != v}
    if wrong:
        return Check("P-3", False, f"model details differ from the pinned values: {wrong}")
    return Check("P-3", True, f"{MODEL} listed with the pinned digest and details; not remote")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def check_model_files(root: Path | None = None, hasher: Callable[[Path], str] = sha256_file) -> Check:
    """P-4: the model manifest and every file it names match the pinned digests and sizes, re-hashed in full."""
    root = root or models_dir()
    manifest_path = root / MODEL_MANIFEST
    try:
        if hasher(manifest_path) != MODEL_MANIFEST_SHA256:
            return Check("P-4", False, "the local model manifest differs from the pinned one")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Check("P-4", False, "the local model manifest could not be read")
    listed = {}
    for entry in [manifest.get("config"), *manifest.get("layers", [])]:
        if not isinstance(entry, dict):
            return Check("P-4", False, "the local model manifest has an unexpected structure")
        listed[str(entry.get("digest", "")).removeprefix("sha256:")] = (entry.get("mediaType"), entry.get("size"))
    if listed != PINNED_FILES:
        return Check("P-4", False, "the local model manifest lists files other than the pinned ones")
    for digest, (_media, size) in PINNED_FILES.items():
        blob = root / "blobs" / f"sha256-{digest}"
        try:
            if blob.stat().st_size != size:
                return Check("P-4", False, f"file {digest[:12]}… has the wrong size")
            if hasher(blob) != digest:
                return Check("P-4", False, f"file {digest[:12]}… does not match its digest")
        except OSError:
            return Check("P-4", False, f"file {digest[:12]}… is missing or unreadable")
    return Check("P-4", True, f"manifest and {len(PINNED_FILES)} model files re-hashed: all match the pinned digests")


def check_listener(runner: Runner = run_command) -> Check:
    """P-5: the process listening on 127.0.0.1:11434 is the Ollama engine (by process name only)."""
    if sys.platform != "win32":
        return Check("P-5", False, "the listener check is implemented for Windows only")
    try:
        name = runner(powershell(LISTENER_SCRIPT)).strip()
    except RuntimeError:
        return Check("P-5", False, "no listener on 127.0.0.1:11434 could be identified")
    if name.lower() != LISTENER_PROCESS:
        return Check("P-5", False, "the listener on 127.0.0.1:11434 is not the Ollama engine")
    return Check("P-5", True, "the listener on 127.0.0.1:11434 is the process 'ollama'")


def adapter_state(runner: Runner = run_command) -> dict[str, Any]:
    """Network adapters by type and status only (no names or hardware addresses)."""
    raw = json.loads(runner(powershell(ADAPTER_SCRIPT)) or "[]")
    rows = raw if isinstance(raw, list) else [raw]
    summary: dict[str, dict[str, int]] = {"physical": {}, "virtual": {}}
    for row in rows:
        kind = "physical" if row.get("hardware") else "virtual"
        status = str(row.get("status"))
        summary[kind][status] = summary[kind].get(status, 0) + 1
    return summary


def check_network_isolation(attested: bool, runner: Runner = run_command) -> tuple[Check, dict[str, Any]]:
    """P-6 (L1-U5, C9): operator attestation AND no physical adapter up. Recorded separately; neither is proof."""
    record: dict[str, Any] = {"operator_attested": bool(attested), "system_reported": None,
                              "statement": ISOLATION_STATEMENT}
    if not attested:
        return Check("P-6", False, "the operator has not attested that the network is disconnected"), record
    if sys.platform != "win32":
        return Check("P-6", False, "adapter state can be observed on Windows only"), record
    try:
        summary = adapter_state(runner)
    except (RuntimeError, ValueError, AttributeError):
        return Check("P-6", False, "network adapter state could not be observed"), record
    record["system_reported"] = summary
    physical = summary["physical"]
    if not physical:
        return Check("P-6", False, "no physical network adapter was observed, so their state is unknown"), record
    if physical.get("Up"):
        return Check("P-6", False, f"{physical['Up']} physical network adapter(s) report 'Up'"), record
    return Check("P-6", True, "operator-attested; no physical adapter reports 'Up'"), record


def check_no_api_key(environ: dict[str, str] | os._Environ[str] = os.environ) -> Check:
    """P-7: no Anthropic credential in this process (the local entry point never uses one)."""
    present = [n for n in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN") if n in environ]
    if present:
        return Check("P-7", False, f"{', '.join(present)} is set in this process's environment; remove it first")
    return Check("P-7", True, "no Anthropic credential in the environment")


def check_clean_tree(state: dict[str, Any]) -> Check:
    """P-8: committed code only: no tracked changes and no untracked files (decision C5, local runs)."""
    if state.get("commit") is None or state.get("dirty_including_untracked") is not False:
        untracked = state.get("untracked") or []
        return Check("P-8", False, "official local runs need a clean, committed working tree "
                                   f"(tracked changes: {state.get('dirty')}, untracked files: {len(untracked)})")
    return Check("P-8", True, f"clean working tree at {state['commit'][:12]}")


def check_dev_only(items: list[Item], all_items: list[Item] | None = None) -> Check:
    """P-9: every selected item is in the dev split; the hold-out split is refused."""
    splits = assign_splits(all_items or load_items())
    held = [i.id for i in items if splits.get(i.id) != "dev"]
    if held or not items:
        return Check("P-9", False, f"local runs use dev items only; refused: {held or 'empty selection'}")
    return Check("P-9", True, f"{len(items)} dev item(s); hold-out refused")


def evidence_path(repo: Path, probe_run_id: str) -> Path | None:
    """Where a pinned profile's probe record is committed; ``None`` for an id that is not a plain probe id."""
    if not PROBE_ID.fullmatch(probe_run_id):
        return None
    return repo / CAPABILITY_EVIDENCE_DIR / f"{probe_run_id}.json"


def capability_problems(profile: SerializationProfile, repo: Path) -> list[str]:
    """Every way the pinned profile disagrees with its recorded probe evidence (empty: consistent)."""
    pinned = {"engine_version": ENGINE_VERSION, "model": MODEL, "model_digest": MODEL_DIGEST,
              "template_digest": TEMPLATE_DIGEST}
    problems = [f"the profile's {name} is {getattr(profile, name)!r}, not the pinned {value!r}"
                for name, value in pinned.items() if getattr(profile, name) != value]
    if not profile.evidence_sha256:
        return [*problems, "the profile names no evidence hash"]
    path = evidence_path(repo, profile.probe_run_id)
    if path is None:
        return [*problems, f"the probe id {profile.probe_run_id!r} is not a plain probe id"]
    try:
        raw = path.read_bytes()
    except OSError:
        return [*problems, f"the probe evidence {CAPABILITY_EVIDENCE_DIR.as_posix()}/{path.name} is missing"]
    if hashlib.sha256(raw).hexdigest() != profile.evidence_sha256:
        return [*problems, "the probe evidence does not match the hash pinned in the profile"]
    try:
        record = json.loads(raw.decode("utf-8"))
        identity = record["identity"]["observed"]
        expected = {"mode": "local:probe", "run_id": profile.probe_run_id, "status": "completed"}
        problems += [f"the evidence {k} is {record.get(k)!r}, expected {v!r}" for k, v in expected.items()
                     if record.get(k) != v]
        passed = {c["id"] for c in record["checks"] if c["passed"] is True}
        if not passed >= set(PROBE_CHECK_IDS) or any(c["passed"] is not True for c in record["checks"]):
            problems.append("the evidence does not show every probe preflight check passing")
        if identity["engine_version"] != profile.engine_version:
            problems.append(f"the evidence engine version {identity['engine_version']!r} differs from the profile")
        served = identity["served_models"]
        if set(served) != set(PROBE_CALL_NAMES) or any(m != profile.model for m in served.values()):
            problems.append("the evidence does not show the profile's model answering every probe call")
        loaded = identity["loaded"]
        if (not isinstance(loaded, list) or len(loaded) != 1 or loaded[0].get("name") != profile.model
                or str(loaded[0].get("digest", "")).removeprefix("sha256:") != profile.model_digest):
            problems.append("the evidence does not show the profile's model and digest loaded")
        established = probe_findings(record["calls"])  # recomputed from the raw calls, not the recorded flags
    except (KeyError, TypeError, AttributeError, ValueError):
        return [*problems, "the probe evidence is malformed"]
    for name in ("schema_format_supported", "explicit_system_replaces_default", "schema_format_inserts_prompt_text",
                 "input_total_includes_cached"):
        if established[name] is None or established[name] != getattr(profile, name):
            problems.append(f"the profile says {name}={getattr(profile, name)!r}, the evidence shows {established[name]!r}")
    return problems


def check_capabilities(profile: SerializationProfile | None, repo: Path) -> Check:
    """P-10: the pinned capability profile exists and agrees with its recorded probe evidence (L1-U3, V-3)."""
    if profile is None:
        return Check("P-10", False, "engine capabilities are not established: the approved capability probe "
                                    "(stage 3) must run and its result be pinned first")
    problems = capability_problems(profile, repo)
    if problems:
        return Check("P-10", False, "the pinned capability profile is not supported by its evidence: "
                                    + "; ".join(problems))
    mode = "schema" if profile.schema_format_supported else "json"
    return Check("P-10", True, f"format mode {mode!r} from probe {profile.probe_run_id}, evidence hash verified")


# --------------------------------------------------------------------------- runtime


def check_running_model(engine: LocalEngine, seen: dict[str, Any] | None = None) -> dict[str, Any]:
    """R-2: the loaded model has the pinned digest and the requested context size; returns observed values.

    ``seen``, if given, receives the loaded models' names and digests before they are judged, so a
    caller can record the observed identity even when the check fails.
    """
    try:
        models = engine.running().get("models")
    except Exception as exc:
        raise LocalAbort(f"R-2: the running-model list could not be read ({type(exc).__name__})") from exc
    if seen is not None:
        seen["loaded"] = [{"name": m.get("name"), "model": m.get("model"), "digest": m.get("digest")}
                          for m in models or [] if isinstance(m, dict)]
    entries = [m for m in models or [] if isinstance(m, dict) and (m.get("name") == MODEL or m.get("model") == MODEL)]
    if len(entries) != 1:
        raise LocalAbort(f"R-2: expected {MODEL} loaded once, found {len(entries)}")
    entry = entries[0]
    if str(entry.get("digest", "")).removeprefix("sha256:") != MODEL_DIGEST:
        raise LocalAbort("R-2: the loaded model's digest differs from the pinned one")
    observed = {k: entry.get(k) for k in ("context_length", "size", "size_vram", "expires_at")}
    if observed["context_length"] != OPTIONS["num_ctx"]:
        raise LocalAbort(f"R-2: loaded context length is {observed['context_length']}, requested {OPTIONS['num_ctx']}")
    return observed


# --------------------------------------------------------------------------- environment and privacy


def total_ram_bytes() -> int | None:
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None
    return int(status.ullTotalPhys)


def hardware() -> dict[str, Any]:
    return {"processor": platform.processor() or None, "logical_cpus": os.cpu_count(),
            "total_ram_bytes": total_ram_bytes()}


def private_markers() -> list[str]:
    """Strings that must never appear in a shareable artifact: home path, user and machine names."""
    home = str(Path.home())
    markers = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    for name in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME"):
        value = os.environ.get(name)
        if value and len(value) >= 3:
            markers.add(value)
    node = platform.node()
    if node and len(node) >= 3:
        markers.add(node)
    return sorted(markers)


def assert_shareable(text: str, markers: list[str] | None = None) -> None:
    """Refuse to write an artifact that contains a private marker or an absolute Windows/POSIX home path."""
    lowered = text.lower()
    found = [m for m in (markers if markers is not None else private_markers()) if m.lower() in lowered]
    if re.search(r"[a-z]:(\\\\|\\|/)users(\\\\|\\|/)|/home/", lowered):
        found.append("absolute home path")
    if found:
        raise LocalAbort(f"refusing to write an artifact containing private information ({len(found)} marker(s))")
