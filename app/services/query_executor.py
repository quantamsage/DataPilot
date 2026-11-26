"""Read-only execution of validated queries against a single dataset table.

Second safety layer, independent of ``sql_validator``. Even if a malicious query
got past validation, SQLite itself enforces:

* the datasets database is opened with ``mode=ro`` and ``PRAGMA query_only``,
  so nothing can be written, created or dropped;
* an authorizer callback allows only SELECT, reads of the one permitted table,
  recursive CTEs and non-blocked functions. Everything else (other tables,
  sqlite_master, PRAGMA, ATTACH, writes, ...) is denied at prepare time;
* a progress handler aborts queries that run longer than the time limit;
* results are capped by an outer LIMIT and ``fetchmany``.

The application database (users, metadata) is a different file and is never
opened here.
"""

import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.sql_validator import DATASET_ALIAS, is_blocked_function

_TABLE_NAME_RE = re.compile(r"^ds_[0-9a-f]{32}$")
_PROGRESS_STEPS = 1000  # VM instructions between timeout checks


class QueryExecutionError(Exception):
    """The query failed. The message is safe to show and to send back to the AI."""


class QueryTimeoutError(QueryExecutionError):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool  # more rows existed than the limit allowed
    duration_ms: float = 0.0
    row_limit: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_json(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "row_limit": self.row_limit,
            "duration_ms": round(self.duration_ms, 1),
        }


def _make_authorizer(table_name: str) -> Callable[[int, str | None, str | None, str | None, str | None], int]:
    allowed_table = table_name.lower()
    recursive = getattr(sqlite3, "SQLITE_RECURSIVE", 33)

    def authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, _source: str | None) -> int:
        if action == sqlite3.SQLITE_SELECT or action == recursive:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            # Reads of CTEs/subquery results carry no schema name; every real
            # table read names its schema ("main", "temp", ...).
            if db_name is None:
                return sqlite3.SQLITE_OK
            if arg1 is not None and arg1.lower() == allowed_table and db_name == "main":
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 is None or is_blocked_function(arg2):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorizer


def open_read_only_connection(db_path: Path, table_name: str) -> sqlite3.Connection:
    """Open the datasets database read-only, restricted to ``table_name``."""
    if not _TABLE_NAME_RE.fullmatch(table_name):
        raise ValueError(f"Invalid dataset table name: {table_name!r}")
    if not db_path.exists():
        raise QueryExecutionError("The dataset storage could not be found.")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_make_authorizer(table_name))
    except Exception:
        conn.close()
        raise
    return conn


def _json_safe(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes of binary data>"
    return value


def _clean_message(message: str, table_name: str) -> str:
    # Never reveal the internal table name; the AI and the user know it as `dataset`.
    return message.replace(table_name, DATASET_ALIAS)


def execute_read_only(
    db_path: Path,
    table_name: str,
    sql: str,
    max_rows: int,
    timeout_seconds: float,
) -> QueryResult:
    """Run one validated SELECT and return at most ``max_rows`` rows."""
    conn = open_read_only_connection(db_path, table_name)
    deadline = time.monotonic() + timeout_seconds
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_STEPS)

    # The newline keeps a trailing `-- comment` (if any slipped through) from
    # swallowing the closing parenthesis.
    wrapped = f"SELECT * FROM (\n{sql}\n) LIMIT {int(max_rows) + 1}"
    started = time.perf_counter()
    try:
        cursor = conn.execute(wrapped)
        fetched = cursor.fetchmany(max_rows + 1)
        columns = [d[0] for d in cursor.description or []]
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise QueryTimeoutError(
                f"The query took longer than {timeout_seconds:g} seconds and was stopped."
            ) from exc
        raise QueryExecutionError(f"SQLite error: {_clean_message(str(exc), table_name)}") from exc
    except (sqlite3.Error, sqlite3.Warning, OverflowError, MemoryError) as exc:
        raise QueryExecutionError(f"SQLite error: {_clean_message(str(exc), table_name)}") from exc
    finally:
        conn.close()

    duration_ms = (time.perf_counter() - started) * 1000
    truncated = len(fetched) > max_rows
    rows = [[_json_safe(v) for v in row] for row in fetched[:max_rows]]
    return QueryResult(columns=columns, rows=rows, truncated=truncated, duration_ms=duration_ms, row_limit=max_rows)
