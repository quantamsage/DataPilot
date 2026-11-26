"""A scripted stand-in for the AI provider (no network, no API key)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.services.analysis_pipeline import SQL_RESPONSE_SCHEMA

Reply = dict[str, Any] | Exception


@dataclass
class Call:
    system: str
    user_message: str
    schema: dict[str, Any]


@dataclass
class FakeProvider:
    """Returns queued replies: ``sql_replies`` for SQL generation, ``explanation`` for explanations.

    ``sql_replies`` may also be a callable taking the question-prompt text, which
    lets one provider answer many different questions.
    """

    sql_replies: list[Reply] | Callable[[str], Reply] = field(default_factory=list)
    explanation: Reply | Callable[[str], Reply] = field(default_factory=lambda: {"explanation": "Here is the answer."})
    calls: list[Call] = field(default_factory=list)

    @property
    def sql_calls(self) -> list[Call]:
        return [c for c in self.calls if c.schema is SQL_RESPONSE_SCHEMA]

    @property
    def explanation_calls(self) -> list[Call]:
        return [c for c in self.calls if c.schema is not SQL_RESPONSE_SCHEMA]

    def complete_json(self, system: str, user_message: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(Call(system, user_message, schema))
        if schema is SQL_RESPONSE_SCHEMA:
            if callable(self.sql_replies):
                reply = self.sql_replies(user_message)
            else:
                if not self.sql_replies:
                    raise AssertionError("FakeProvider ran out of SQL replies")
                reply = self.sql_replies.pop(0)
        else:
            reply = self.explanation(user_message) if callable(self.explanation) else self.explanation
        if isinstance(reply, Exception):
            raise reply
        return reply


def sql(query: str, reason: str = "Query the dataset.") -> dict[str, Any]:
    return {"answerable": True, "sql": query, "reason": reason}


def cannot(reason: str) -> dict[str, Any]:
    return {"answerable": False, "sql": "", "reason": reason}
