"""Offline re-check of failed attempts (design §7.3, Judy's decision 3).

``run_analysis`` keeps each failed attempt only as ``Attempt(sql, error)``. To say
*why* an attempt failed, this module re-derives the kind:

* ``sql is None``                 -> ``response_format`` (recorded directly, not reconstructed)
* the same ``validate_query`` with the same ``restricted_columns`` refuses it
                                  -> ``validator_refusal`` (reconstructed)
* the validator accepts it        -> ``execution_error`` (reconstructed, by elimination:
                                     ``run_analysis`` records only those two kinds for
                                     an attempt that has SQL)

The executor is never re-run. Each reconstructed label is checked against the
recorded message: a validator refusal must reproduce the recorded message exactly,
and an accepted query must have a recorded message in the executor's own forms. Any
contradiction gives ``unresolved``, reported separately and never guessed.

Labels carry ``source``: ``recorded`` or ``reconstructed``. Reports must show which.
Re-checks are only valid at the commit, dataset metadata and restrictions of the run;
the caller passes those in.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.services.sql_validator import SQLValidationError, validate_query

_EXECUTION_MESSAGES = (
    re.compile(r"^SQLite error: "),
    re.compile(r"^The query took longer than \S+ seconds and was stopped\.$"),
    re.compile(r"^The dataset storage could not be found\.$"),
)


@dataclass(frozen=True)
class AttemptKind:
    kind: str  # response_format | validator_refusal | execution_error | unresolved
    source: str  # recorded | reconstructed
    detail: str = ""

    def to_json(self) -> dict[str, str]:
        return {"kind": self.kind, "source": self.source, "detail": self.detail}


def is_execution_message(message: str) -> bool:
    return any(p.search(message) for p in _EXECUTION_MESSAGES)


def classify_attempt(sql: str | None, error: str, table_name: str, restricted: Mapping[str, str]) -> AttemptKind:
    if sql is None:
        return AttemptKind("response_format", "recorded", error)
    try:
        validate_query(sql, table_name, restricted)
    except SQLValidationError as exc:
        if str(exc) == error:
            return AttemptKind("validator_refusal", "reconstructed", error)
        return AttemptKind("unresolved", "reconstructed",
                           f"validator refuses now with {str(exc)!r} but the recorded message was {error!r}")
    if is_execution_message(error):
        return AttemptKind("execution_error", "reconstructed", error)
    return AttemptKind("unresolved", "reconstructed",
                       f"validator accepts the query but the recorded message is not an execution error: {error!r}")


def classify_attempts(attempts: list[dict[str, Any]], table_name: str,
                      restricted: Mapping[str, str]) -> list[AttemptKind]:
    return [classify_attempt(a.get("sql"), a.get("error", ""), table_name, restricted) for a in attempts]
