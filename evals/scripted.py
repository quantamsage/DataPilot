"""Offline stand-ins for the AI provider and the canned runs used to validate every item.

``ScriptedProvider`` returns fixed replies (no network, no key). ``run_item`` sends one
question through the real ``run_analysis`` with the same arguments
``ask_question`` uses, so a reference query is checked by DataPilot's own
validator, read-only executor, column restrictions and row limits.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.services.analysis_pipeline import (
    SQL_RESPONSE_SCHEMA,
    AnalysisOutcome,
    run_analysis,
)
from evals.benchmark import Item
from evals.workspace import Workspace

CANNED_EXPLANATION = {"explanation": "Canned explanation (offline validation run)."}


@dataclass
class ScriptedProvider:
    """SQL replies in order; once they run out, the last one is repeated."""

    sql_replies: list[dict[str, Any]]
    explanation: dict[str, Any] | Callable[[str], dict[str, Any]] = field(default_factory=lambda: dict(CANNED_EXPLANATION))
    sql_calls: int = 0

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        if schema is SQL_RESPONSE_SCHEMA:
            if not self.sql_replies:
                raise AssertionError("ScriptedProvider has no SQL replies")
            reply = self.sql_replies[min(self.sql_calls, len(self.sql_replies) - 1)]
            self.sql_calls += 1
            return dict(reply)
        return self.explanation(user_message) if callable(self.explanation) else dict(self.explanation)


def sql_reply(query: str) -> dict[str, Any]:
    return {"answerable": True, "sql": query, "reason": "Canned reply."}


def refusal_reply(reason: str) -> dict[str, Any]:
    return {"answerable": False, "sql": "", "reason": reason}


def reply_for(entry: dict[str, Any]) -> dict[str, Any]:
    """A reference or negative entry ({"sql": ...} or {"refuse": ...}) as a model reply."""
    return sql_reply(entry["sql"]) if "sql" in entry else refusal_reply(entry["refuse"])


def run_item(workspace: Workspace, item: Item, replies: list[dict[str, Any]]) -> AnalysisOutcome:
    prepared = workspace.prepare(item.dataset)
    return run_analysis(
        item.question,
        provider=ScriptedProvider(list(replies)),
        schema_context=prepared.schema_context,
        db_path=workspace.settings.datasets_database_path,
        table_name=prepared.table_name,
        config=workspace.config,
        restricted_columns=prepared.restricted,
    )


def canned_replies(item: Item, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Correction probes start with their seeded first reply, then the entry."""
    replies = [sql_reply(item.seed_first_reply)] if item.seed_first_reply else []
    return [*replies, reply_for(entry)]
