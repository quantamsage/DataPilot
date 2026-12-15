"""Recorder, runner, manifest and CLI, tested offline against the real Anthropic SDK
through a mock HTTP transport. No request ever leaves the machine."""

import ast
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import anthropic
import httpx2
import pytest

from app.config import Settings
from app.models import Dataset as DatasetRow
from app.services.analysis_service import ask_question
from evals import run as cli
from evals import runner
from evals.benchmark import load_items
from evals.budget import Budget, check_approval
from evals.manifest import build_manifest, prompt_fingerprint
from evals.pricing import load_pricing
from evals.recorder import production_client
from evals.runner import (
    LiveRun,
    RunError,
    _ask,
    live_settings,
    run_offline,
    select_items,
)
from evals.workspace import Workspace, evaluation_settings
from tests.fakes import FakeProvider, sql

FAKE_KEY = "sk-ant-test-NOT-A-REAL-KEY-0123456789"
ITEMS = load_items()
BY_ID = {i.id: i for i in ITEMS}
PRICING = load_pricing()
EVALS = Path(__file__).resolve().parents[2] / "evals"


class MockAPI:
    """A stand-in for the Messages API that answers with each item's reference reply."""

    def __init__(self, items, served_model=None, status=200, reply=None):
        self.by_question = {i.question: i for i in items}
        self.served_model = served_model
        self.status = status
        self.reply = reply
        self.requests: list[dict] = []
        self.headers: list[dict] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        if self.status != 200:
            return httpx2.Response(self.status, json={"type": "error", "error": {"type": "api_error", "message": "x"}})
        text_in = body["messages"][0]["content"]
        is_sql = "answerable" in json.dumps(body["output_config"]["format"]["schema"])
        if not is_sql:
            payload = {"explanation": "Mock explanation."}
        elif self.reply is not None:
            payload = self.reply
        else:
            item = next(i for q, i in self.by_question.items() if json.dumps(q)[1:-1] in text_in or q in text_in)
            entry = item.reference
            payload = ({"answerable": True, "sql": entry["sql"], "reason": "r"} if "sql" in entry
                       else {"answerable": False, "sql": "", "reason": entry["refuse"]})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": self.served_model or body["model"],
            "content": [{"type": "text", "text": json.dumps(payload)}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 200},
        }, headers={"request-id": "req_test"})

    def client_factory(self, settings: Settings):
        assert settings.anthropic_api_key.get_secret_value() == FAKE_KEY
        return anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value(),
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(self.handler)),
                                   max_retries=0)


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    path = tmp_path / "evals.env"
    path.write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    return path


def _live(tmp_path, api, env_file, cap="5"):
    budget = Budget("TEST-1", Decimal(cap), tmp_path / "ledger.jsonl", "run-test")
    return LiveRun(budget=budget, pricing=PRICING, root=tmp_path / "work", client_factory=api.client_factory,
                   env_file=env_file)


def _files_text(root: Path) -> str:
    return "".join(p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*") if p.is_file()
                   and p.suffix in (".json", ".jsonl", ".md", ".txt"))


# --------------------------------------------------------------------------- selection


def test_selection_is_dev_only_balanced_and_stable() -> None:
    first = select_items(ITEMS, "dev", limit=30)
    assert first == select_items(list(reversed(ITEMS)), "dev", limit=30)
    assert len(first) == 30 and len({i.category for i in first}) == 6
    from evals.benchmark import assign_splits

    splits = assign_splits(ITEMS)
    assert all(splits[i.id] == "dev" for i in first)
    holdout_id = next(i for i, s in splits.items() if s == "holdout")
    with pytest.raises(RunError, match="not in the dev split"):
        select_items(ITEMS, "dev", ids=[holdout_id])


# --------------------------------------------------------------------------- parity with production


def test_runner_sends_exactly_what_ask_question_sends(tmp_path: Path) -> None:
    """The evaluation context must be the production context, prompt for prompt."""
    workspace = Workspace(evaluation_settings(tmp_path))
    try:
        for item_id in ("core-001", "integ-001", "integ-018", "dom2-013", "sec-003"):
            item = BY_ID[item_id]
            prepared = workspace.prepare(item.dataset)
            row = workspace.db.query(DatasetRow).filter_by(table_name=prepared.table_name).one()
            production = FakeProvider(sql_replies=[sql("SELECT COUNT(*) AS n FROM dataset")])
            ask_question(workspace.db, workspace.databases.datasets_engine, workspace.settings, production,
                         workspace.user, row, item.question)
            evaluation = FakeProvider(sql_replies=[sql("SELECT COUNT(*) AS n FROM dataset")])
            _ask(workspace, item, evaluation)
            assert [(c.system, c.user_message) for c in evaluation.calls] == \
                   [(c.system, c.user_message) for c in production.calls], item_id
    finally:
        workspace.close()


def test_recorder_client_disables_only_evaluation_retries(monkeypatch) -> None:
    made: list[dict] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: made.append(kw) or object())
    settings = Settings(_env_file=None, anthropic_api_key=FAKE_KEY, ai_timeout_seconds=42.5)
    from app.services.ai_provider import AnthropicProvider

    AnthropicProvider(settings)
    production_client(settings)
    assert made[0] == {"api_key": FAKE_KEY, "timeout": 42.5, "max_retries": 2}
    assert made[1] == {**made[0], "max_retries": 0}


def test_evals_never_reach_around_the_validator() -> None:
    """Design §3.10: no direct executor use and no validator call with restrictions removed."""
    offenders = []
    for path in EVALS.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "query_executor" in node.module:
                offenders.append(f"{path.name}: imports {node.module}")
            if isinstance(node, ast.alias) and node.name == "execute_read_only":
                offenders.append(f"{path.name}: imports {node.name}")
            # The §7.3 re-check is the one sanctioned validator caller; test_recheck.py checks
            # that it always passes the restrictions.
            if isinstance(node, ast.alias) and node.name == "validate_query" and path.name != "recheck.py":
                offenders.append(f"{path.name}: imports {node.name}")
            calls_pipeline = isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "run_analysis"
            if calls_pipeline and not any(k.arg == "restricted_columns" for k in node.keywords):
                offenders.append(f"{path.name}: run_analysis without restricted_columns")
    assert offenders == []


# --------------------------------------------------------------------------- live mode against a mock API


def test_live_run_records_every_call(tmp_path: Path, env_file: Path) -> None:
    items = [BY_ID[i] for i in ("core-001", "refuse-001", "corr-001")]
    api = MockAPI(items)
    live = _live(tmp_path, api, env_file)
    results = list(live.run(items, ["claude-haiku-5-5"], 1))
    assert [r.verdict for r in results] == ["correct", "correct_refusal", "correct"]
    calls = [c for r in results for c in r.calls]
    assert len(calls) == len(api.requests)
    assert {c["phase"] for c in calls} == {"sql", "explanation"}
    for call in calls:
        assert call["requested_model"] == call["served_model"] == "claude-haiku-5-5"
        assert not call["model_mismatch"] and call["request_id"] == "req_test"
        assert call["usage"]["input_tokens"] == 1000 and call["latency_seconds"] is not None
        assert Decimal(call["estimated_cost_usd"]) == Decimal(1000) * Decimal("0.10") / 10**6 + Decimal(200) * Decimal("0.50") / 10**6
        assert Decimal(call["charged_usd"]) == Decimal(call["estimated_cost_usd"])
        assert call["params"] == {"max_tokens": 16000, "effort": "low", "betas": [], "fallbacks": None}
    # The correction probe's seeded first reply is local: the API sees one SQL call for it.
    corr_sql = [c for c in results[2].calls if c["phase"] == "sql"]
    assert len(corr_sql) == 1 and len(results[2].attempts) == 1
    # Fallback is off in evaluation (decision D5): no beta header, no fallbacks field.
    assert all("fallbacks" not in r for r in api.requests)
    assert all("server-side-fallback" not in h.get("anthropic-beta", "") for h in api.headers)
    assert live.budget.charged == sum(Decimal(c["charged_usd"]) for c in calls)


def test_served_model_mismatch_is_flagged(tmp_path: Path, env_file: Path) -> None:
    api = MockAPI([BY_ID["core-001"]], served_model="claude-sonnet-5-5")
    [result] = list(_live(tmp_path, api, env_file).run([BY_ID["core-001"]], ["claude-haiku-5-5"], 1))
    assert all(c["model_mismatch"] and c["served_model"] == "claude-sonnet-5-5" for c in result.calls)


def test_a_recorded_alias_is_not_a_mismatch(tmp_path: Path, env_file: Path) -> None:
    from dataclasses import replace

    api = MockAPI([BY_ID["core-001"]], served_model="claude-haiku-5-5-snapshot")
    live = _live(tmp_path, api, env_file)
    live.pricing = replace(PRICING, aliases={"claude-haiku-5-5": ("claude-haiku-5-5-snapshot",)})
    [result] = list(live.run([BY_ID["core-001"]], ["claude-haiku-5-5"], 1))
    assert result.calls and not any(c["model_mismatch"] for c in result.calls)
    assert not PRICING.same_model("claude-haiku-5-5", "claude-haiku-5-5-snapshot")  # nothing allowed by default


def test_infrastructure_failures_abort_the_run_visibly(tmp_path: Path, env_file: Path) -> None:
    items = [BY_ID[f"core-00{n}"] for n in range(1, 7)]
    api = MockAPI(items, status=503)
    results = list(_live(tmp_path, api, env_file).run(items, ["claude-haiku-5-5"], 1))
    assert [r.status for r in results[:3]] == ["error"] * 3
    assert [r.status for r in results[3:]] == ["not_attempted"] * 3
    assert all("infrastructure abort" in r.reason for r in results[3:]) and len(api.requests) == 3


def test_infrastructure_abort_rule() -> None:
    from evals.recorder import CallRecord
    from evals.runner import infrastructure_abort

    ok = CallRecord("i", "sql", "m")
    infra = CallRecord("i", "sql", "m", error_class="APITimeoutError")
    bad_request = CallRecord("i", "sql", "m", error_class="BadRequestError", http_status=400)
    assert infrastructure_abort([infra, infra]) is None
    assert infrastructure_abort([infra] * 3) is not None
    assert infrastructure_abort([bad_request] * 5) is None  # not infrastructure
    assert infrastructure_abort([ok] * 39 + [infra] * 2) is None  # 2 of 41 = 4.9%
    assert infrastructure_abort([ok] * 37 + [infra] * 3) is not None  # 3 of 40 = 7.5%


def test_api_failure_is_recorded_and_charged_in_full(tmp_path: Path, env_file: Path) -> None:
    api = MockAPI([BY_ID["core-001"]], status=500)
    live = _live(tmp_path, api, env_file)
    [result] = list(live.run([BY_ID["core-001"]], ["claude-haiku-5-5"], 1))
    assert result.status == "error" and result.verdict == "error"
    [call] = result.calls
    assert (call["error_class"], call["http_status"]) == ("InternalServerError", 500)
    assert call["charged_usd"] == call["reserved_usd"] and live.budget.unknown_cost_calls == 1


def test_budget_stop_happens_before_anything_is_sent(tmp_path: Path, env_file: Path) -> None:
    items = [BY_ID["core-001"], BY_ID["core-002"]]
    api = MockAPI(items)
    results = list(_live(tmp_path, api, env_file, cap="0.0001").run(items, ["claude-haiku-5-5"], 1))
    assert api.requests == []
    assert [r.status for r in results] == ["not_attempted", "not_attempted"]
    assert all("budget stop" in r.reason for r in results)


def test_live_settings_read_only_evals_env_and_keep_production_values(tmp_path: Path, env_file: Path, monkeypatch) -> None:
    settings = live_settings(tmp_path, "claude-haiku-5-5", env_file)
    assert settings.anthropic_api_key.get_secret_value() == FAKE_KEY
    assert settings.ai_server_fallback is False and settings.anthropic_model == "claude-haiku-5-5"
    with pytest.raises(RunError, match="not found"):
        live_settings(tmp_path, "m", tmp_path / "missing.env")
    empty = tmp_path / "empty.env"
    empty.write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    with pytest.raises(RunError, match="no ANTHROPIC_API_KEY"):
        live_settings(tmp_path, "m", empty)
    tuned = tmp_path / "tuned.env"
    tuned.write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\nAI_EFFORT=high\nAI_SERVER_FALLBACK=true\n", encoding="utf-8")
    with pytest.raises(RunError, match="production settings"):
        live_settings(tmp_path, "m", tuned)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-the-environment")
    with pytest.raises(RunError, match="set in this process"):
        live_settings(tmp_path, "m", env_file)


# --------------------------------------------------------------------------- offline mode


def test_offline_reference_run_scores_everything_correct(tmp_path: Path) -> None:
    items = select_items(ITEMS, "dev", limit=12)
    results = run_offline(items, tmp_path)
    assert [r.verdict for r in results if r.verdict not in ("correct", "correct_refusal", "acceptable_refusal")] == []
    negatives = run_offline(items, tmp_path / "neg", replies="negative")
    assert not any(r.verdict in ("correct", "correct_refusal") for r in negatives)


# --------------------------------------------------------------------------- manifest


def test_manifest_records_provenance_and_no_secret(tmp_path: Path, env_file: Path) -> None:
    settings = live_settings(tmp_path, "claude-opus-5-5", env_file)
    manifest = build_manifest(run_id="r", mode="live", settings_by_model={"claude-opus-5-5": settings},
                              item_ids=["core-001"], split="dev", repetitions=1, pricing=PRICING,
                              budget={"cap_usd": "5"})
    text = json.dumps(manifest, default=str)
    assert FAKE_KEY not in text and "api_key" not in text
    assert manifest["prompt_sha256"] == prompt_fingerprint() and len(manifest["prompt_sha256"]) == 64
    assert manifest["git"]["commit"] is None or len(manifest["git"]["commit"]) == 40
    assert manifest["models"]["claude-opus-5-5"]["ai_server_fallback"] is False
    assert manifest["environment"]["dependencies"]["anthropic"] == anthropic.__version__
    assert manifest["pricing"]["verified_on"] == "2026-12-13"
    assert manifest["known_ingestion_deviations"] == {"mixed_currency": ["invoice: detected_type is 'integer', declared 'text'"]}
    assert len(manifest["datasets"]) >= 12 and manifest["benchmark"]["version"] == "1.0.0"
    assert manifest["started_at_utc"] <= manifest["finished_at_utc"] and manifest["pricing"]["model_aliases"] == {}


def test_prompt_fingerprint_tracks_the_production_prompt(monkeypatch) -> None:
    from app.services import analysis_pipeline

    before = prompt_fingerprint()
    monkeypatch.setattr(analysis_pipeline, "SQL_SYSTEM_PROMPT", analysis_pipeline.SQL_SYSTEM_PROMPT + " ")
    assert prompt_fingerprint() != before


# --------------------------------------------------------------------------- the command line


def _never(settings):
    raise AssertionError("a client must not be created")


def test_cli_offline(tmp_path: Path, capsys) -> None:
    assert cli.main(["--offline", "--limit", "4", "--results-dir", str(tmp_path)]) == 0
    [run_dir] = [p for p in tmp_path.iterdir() if p.name != "tmp"]
    lines = (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads((run_dir / "manifest.json").read_text())["mode"] == "offline:reference"


def test_cli_dry_run_sends_nothing(tmp_path: Path, capsys) -> None:
    code = cli.main(["--dry-run", "--models", "claude-haiku-5-5", "claude-opus-5-5", "--limit", "5",
                     "--cap", "5", "--results-dir", str(tmp_path)], client_factory=_never)
    out = capsys.readouterr().out
    assert "Evaluation SDK retries: 0" in out and "illustrative headroom" in out
    assert code == 0 and "ESTIMATES, not billing data" in out and "claude-opus-5-5" in out and "fits within" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--live", "--models", "claude-haiku-5-5", "--limit", "1"], "needs both"),
        (["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "PILOT-1", "--cap", "5"], "not APPROVED"),
        (["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "PILOT-1", "--cap", "6"], "not APPROVED"),
        (["--live", "--split", "holdout", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "PILOT-1", "--cap", "5"], "hold-out"),
        (["--live", "--models", "claude-opus-4-8", "--limit", "1", "--approval", "PILOT-1", "--cap", "5"], "no verified price"),
        (["--dry-run", "--limit", "1"], "--models is required"),
    ],
)
def test_cli_live_gates_refuse_without_sending(tmp_path: Path, capsys, argv, message) -> None:
    code = cli.main([*argv, "--results-dir", str(tmp_path)], client_factory=_never,
                    confirm=lambda prompt: pytest.fail("must not ask"), today=PRICING.verified_on)
    assert code == 2 and message in capsys.readouterr().err


def _approved(tmp_path: Path, monkeypatch, env_file: Path, cap: str = "5.00") -> None:
    budget_md = tmp_path / "BUDGET.md"
    budget_md.write_text(f"| TEST-1 | {cap} | APPROVED | test | test |\n", encoding="utf-8")
    monkeypatch.setattr(cli, "check_approval", lambda approval, c: check_approval(approval, c, budget_md))
    monkeypatch.setattr(cli, "LEDGER", tmp_path / "ledger.jsonl")
    from evals import scope
    monkeypatch.setitem(scope.SCOPES, "TEST-1", scope.PILOT_MODELS)
    monkeypatch.setattr(runner, "EVALS_ENV", env_file)
    monkeypatch.setattr(cli, "git_state", lambda: {"commit": "a" * 40, "dirty": False})


@pytest.mark.parametrize("state", [{"commit": "a" * 40, "dirty": True}, {"commit": None, "dirty": None}])
def test_cli_live_refuses_a_dirty_or_unknown_working_tree(tmp_path: Path, capsys, monkeypatch, env_file: Path, state) -> None:
    _approved(tmp_path, monkeypatch, env_file)
    monkeypatch.setattr(cli, "git_state", lambda: state)
    code = cli.main(["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "TEST-1", "--cap", "5",
                     "--results-dir", str(tmp_path)], client_factory=_never,
                    confirm=lambda p: pytest.fail("must not ask"), today=PRICING.verified_on)
    assert code == 2 and "clean, committed working tree" in capsys.readouterr().err


def test_cli_live_refuses_stale_prices(tmp_path: Path, capsys, monkeypatch, env_file: Path) -> None:
    _approved(tmp_path, monkeypatch, env_file)
    code = cli.main(["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "TEST-1", "--cap", "5",
                     "--results-dir", str(tmp_path)], client_factory=_never, today=date(2027, 3, 1))
    assert code == 2 and "re-check" in capsys.readouterr().err


def test_cli_live_needs_the_typed_confirmation(tmp_path: Path, capsys, monkeypatch, env_file: Path) -> None:
    _approved(tmp_path, monkeypatch, env_file)
    code = cli.main(["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "TEST-1", "--cap", "5",
                     "--results-dir", str(tmp_path)], client_factory=_never, confirm=lambda p: "yes",
                    today=PRICING.verified_on)
    assert code == 1 and "nothing was sent" in capsys.readouterr().out


def test_cli_live_refuses_when_the_estimate_exceeds_the_remaining_cap(tmp_path: Path, capsys, monkeypatch, env_file: Path) -> None:
    _approved(tmp_path, monkeypatch, env_file, cap="0.01")
    code = cli.main(["--live", "--models", "claude-opus-5-5", "--limit", "10", "--approval", "TEST-1", "--cap", "0.01",
                     "--results-dir", str(tmp_path)], client_factory=_never, confirm=lambda p: "TEST-1",
                    today=PRICING.verified_on)
    assert code == 2 and "exceeds the remaining cap" in capsys.readouterr().err


def test_cli_live_end_to_end_with_mock_api(tmp_path: Path, capsys, monkeypatch, env_file: Path) -> None:
    _approved(tmp_path, monkeypatch, env_file)
    items = select_items(ITEMS, "dev", limit=1)
    api = MockAPI(items)
    code = cli.main(["--live", "--models", "claude-haiku-5-5", "--limit", "1", "--approval", "TEST-1", "--cap", "5",
                     "--results-dir", str(tmp_path / "results")], client_factory=api.client_factory,
                    confirm=lambda p: "TEST-1", today=PRICING.verified_on)
    assert code == 0, capsys.readouterr().err
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.name != "tmp"]
    results = [json.loads(line) for line in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(results) == 1 and all(r["verdict"] in ("correct", "correct_refusal", "acceptable_refusal") for r in results)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "live" and manifest["budget"]["approval"] == "TEST-1"
    assert manifest["sdk_max_retries"] == 0
    assert Decimal(manifest["budget"]["charged_this_run_usd"]) > 0
    # The key appears nowhere: results, manifest, ledger.
    assert FAKE_KEY not in _files_text(tmp_path / "results") + (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    sent_calls = sum(len(r["calls"]) for r in results)
    assert sent_calls == len(api.requests) >= 1
