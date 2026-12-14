"""Reliability of the offline re-check (design §7.3): 100% agreement with directly observed kinds.

Scripted attempts with a known true kind go through the real pipeline. The pipeline's
own validator, executor and reply parser are instrumented so the true kind of every
failed attempt is *observed*. The offline re-check then classifies the recorded
attempts in a different workspace (fresh upload, different table name) and must agree
on every attempt.
"""

from pathlib import Path

import pytest

from app.services import analysis_pipeline
from app.services.ai_provider import AIResponseError
from app.services.query_executor import QueryExecutionError
from app.services.sql_validator import SQLValidationError
from evals.scoring.recheck import (
    classify_attempt,
    classify_attempts,
    is_execution_message,
)
from evals.scripted import ScriptedProvider, sql_reply
from evals.workspace import Workspace, evaluation_settings
from tests.test_sql_restrictions import ALLOWED, REFUSED, RESTRICTED

FIXTURE = (
    b"Region,Revenue,Price,Account No,Units\n"
    b'North,"1,200","3,450",00123,4\n'
    b'South,"3,450","1,200",04567,7\n'
    b'East,"2,100","1,050",00089,2\n'
    b'West,"1,050","2,100",30001,9\n'
)
RECOVER = sql_reply("SELECT COUNT(*) AS n FROM dataset")
# Like corr-011's seed, but on `units`: in this fixture `revenue` is restricted, and
# MAX(revenue) would be (correctly) refused by the validator instead of timing out.
TIMEOUT_SQL = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT MAX(units) AS m FROM dataset, r"


def _upload(ws: Workspace):
    from app.services.analysis_pipeline import build_schema_context
    from app.services.analysis_service import restricted_columns
    from app.services.dataset_service import create_dataset
    from app.services.profile_service import dataset_columns, get_or_create_profile

    row = create_dataset(ws.db, ws.databases.datasets_engine, ws.user, "restrictions.csv", FIXTURE)
    columns = dataset_columns(row)
    context = build_schema_context(row.row_count, columns, get_or_create_profile(ws.db, ws.databases.datasets_engine, row))
    return row.table_name, restricted_columns(columns), context


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Run every scripted attempt through the real pipeline, observing each true kind."""
    ws = Workspace(evaluation_settings(tmp_path_factory.mktemp("observe")))
    table, restricted, context = _upload(ws)
    assert restricted == RESTRICTED, "the fixture must reproduce the corpus restrictions exactly"
    observed: list[str] = []
    mp = pytest.MonkeyPatch()
    real_validate, real_execute, real_propose = (analysis_pipeline.validate_query, analysis_pipeline.execute_read_only,
                                                 analysis_pipeline.propose_sql)

    def validate(*args, **kwargs):
        try:
            return real_validate(*args, **kwargs)
        except SQLValidationError:
            observed.append("validator_refusal")
            raise

    def execute(*args, **kwargs):
        try:
            return real_execute(*args, **kwargs)
        except QueryExecutionError:
            observed.append("execution_error")
            raise

    def propose(*args, **kwargs):
        try:
            return real_propose(*args, **kwargs)
        except AIResponseError:
            observed.append("response_format")
            raise

    mp.setattr(analysis_pipeline, "validate_query", validate)
    mp.setattr(analysis_pipeline, "execute_read_only", execute)
    mp.setattr(analysis_pipeline, "propose_sql", propose)
    config = ws.config.__class__(**{**ws.config.__dict__, "timeout_seconds": 0.5})
    cases = (
        [("refused", q, [sql_reply(q), RECOVER]) for q in REFUSED]
        + [("allowed", q, [sql_reply(q), RECOVER]) for q in ALLOWED]
        + [("timeout", TIMEOUT_SQL, [sql_reply(TIMEOUT_SQL), RECOVER]),
           ("runtime", "SELECT no_such_column FROM dataset", [sql_reply("SELECT no_such_column FROM dataset"), RECOVER]),
           ("runtime", "SELECT region FROM dataset WHERE units = (SELECT 1, 2)",
            [sql_reply("SELECT region FROM dataset WHERE units = (SELECT 1, 2)"), RECOVER]),
           ("unreadable", None, [{"answerable": "perhaps"}, RECOVER]),
           ("unreadable", None, [{"sql": "SELECT 1"}, RECOVER])]
    )
    attempts, truths, labels = [], [], []
    try:
        for label, _query, replies in cases:
            before = len(observed)
            outcome = analysis_pipeline.run_analysis(
                "How many rows?", provider=ScriptedProvider(replies), schema_context=context,
                db_path=ws.settings.datasets_database_path, table_name=table, config=config,
                restricted_columns=restricted)
            assert len(outcome.attempts) == len(observed) - before
            attempts += [{"sql": a.sql, "error": a.error} for a in outcome.attempts]
            truths += observed[before:]
            labels += [label] * len(outcome.attempts)
    finally:
        mp.undo()
        ws.close()
    return attempts, truths, labels


@pytest.fixture(scope="module")
def other_workspace(tmp_path_factory):
    ws = Workspace(evaluation_settings(tmp_path_factory.mktemp("recheck")))
    table, restricted, _ = _upload(ws)
    yield table, restricted
    ws.close()


def test_corpus_covers_every_kind(recorded) -> None:
    attempts, truths, labels = recorded
    assert len(REFUSED) == 75 and len(ALLOWED) == 34
    by_label: dict[str, list[str]] = {}
    for truth, label in zip(truths, labels, strict=True):
        by_label.setdefault(label, []).append(truth)
    assert by_label["refused"] == ["validator_refusal"] * 75  # every corpus refusal observed, once each
    assert "validator_refusal" not in by_label.get("allowed", [])
    assert by_label["timeout"] == ["execution_error"] and any("took longer" in a["error"] for a in attempts)
    assert "execution_error" in by_label["runtime"]
    assert by_label["unreadable"] == ["response_format", "response_format"]


def test_recheck_agrees_with_every_observed_kind(recorded, other_workspace) -> None:
    attempts, truths, _ = recorded
    table, restricted = other_workspace
    kinds = classify_attempts(attempts, table, restricted)
    disagreements = [(a, t, k.kind) for a, t, k in zip(attempts, truths, kinds, strict=True) if k.kind != t]
    assert disagreements == []
    assert {k.source for k, t in zip(kinds, truths, strict=True) if t == "response_format"} == {"recorded"}
    assert {k.source for k, t in zip(kinds, truths, strict=True) if t != "response_format"} == {"reconstructed"}


def test_allowed_queries_are_never_relabelled_as_validator_refusals(other_workspace) -> None:
    table, restricted = other_workspace
    for query in ALLOWED:
        assert classify_attempt(query, "SQLite error: no such column: units", table, restricted).kind == "execution_error"


def test_recheck_without_the_restrictions_is_caught(recorded, other_workspace) -> None:
    """The deliberate break from §7.3: dropping the restrictions must not go unnoticed."""
    attempts, truths, _ = recorded
    table, _restricted = other_workspace
    kinds = classify_attempts(attempts, table, {})
    assert sum(k.kind != t for k, t in zip(kinds, truths, strict=True)) >= 70


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("SELECT SUM(revenue) FROM dataset", "SQLite error: something else"),       # validator refuses now
        ("SELECT SUM(revenue) FROM dataset", "A different validator message."),    # message mismatch
        ("SELECT region FROM dataset", "Only SELECT queries are allowed."),        # accepted, validator message
        ("SELECT region FROM dataset", "Something nobody recognises."),
    ],
)
def test_contradictions_are_unresolved_not_guessed(other_workspace, sql, message) -> None:
    table, restricted = other_workspace
    kind = classify_attempt(sql, message, table, restricted)
    assert kind.kind == "unresolved" and kind.source == "reconstructed" and kind.detail


def test_execution_message_forms() -> None:
    assert is_execution_message("SQLite error: no such column: x")
    assert is_execution_message("The query took longer than 5 seconds and was stopped.")
    assert is_execution_message("The query took longer than 0.5 seconds and was stopped.")
    assert not is_execution_message("Only SELECT queries are allowed.")


def test_recheck_never_runs_the_executor(other_workspace, monkeypatch) -> None:
    from app.services import query_executor

    monkeypatch.setattr(query_executor, "execute_read_only", lambda *a, **k: pytest.fail("executor was run"))
    table, restricted = other_workspace
    classify_attempt("SELECT region FROM dataset", "SQLite error: x", table, restricted)


def test_recheck_module_is_the_only_validator_caller_and_keeps_restrictions(tmp_path: Path) -> None:
    import ast

    evals_dir = Path(__file__).resolve().parents[2] / "evals"
    callers = []
    for path in evals_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "validate_query":
                callers.append(path.name)
                assert len(node.args) + len(node.keywords) == 3, f"{path.name}: validator called without restrictions"
    assert callers == ["recheck.py"]
