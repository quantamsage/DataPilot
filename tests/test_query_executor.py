"""The read-only execution layer, tested both with validated SQL and with raw
SQL that deliberately bypasses the validator."""

import sqlite3
from pathlib import Path

import pytest

from app.services.query_executor import (
    QueryExecutionError,
    QueryTimeoutError,
    execute_read_only,
    open_read_only_connection,
)
from app.services.sql_validator import validate_query

TABLE = "ds_" + "a" * 32
OTHER = "ds_" + "b" * 32


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "datasets.db"
    conn = sqlite3.connect(path)
    conn.execute(f'CREATE TABLE "{TABLE}" (id INTEGER, product TEXT, revenue REAL)')
    conn.executemany(f'INSERT INTO "{TABLE}" VALUES (?, ?, ?)', [(i, f"p{i % 3}", i * 1.5) for i in range(1, 51)])
    conn.execute(f'CREATE TABLE "{OTHER}" (secret TEXT)')
    conn.execute(f"INSERT INTO \"{OTHER}\" VALUES ('other user data')")
    conn.execute("CREATE TABLE users (email TEXT, password_hash TEXT)")
    conn.execute("INSERT INTO users VALUES ('a@example.com', 'hash')")
    conn.commit()
    conn.close()
    return path


def run(db_path: Path, sql: str, max_rows: int = 100, timeout: float = 5.0):
    return execute_read_only(db_path, TABLE, sql, max_rows=max_rows, timeout_seconds=timeout)


def run_validated(db_path: Path, sql: str, **kw):
    return run(db_path, validate_query(sql, TABLE).executable_sql, **kw)


def _row_count(db_path: Path, table: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    finally:
        conn.close()


# ------------------------------------------------------------------ normal execution


def test_runs_validated_query(db_path: Path) -> None:
    result = run_validated(db_path, "SELECT product, SUM(revenue) AS total FROM dataset GROUP BY product ORDER BY product")
    assert result.columns == ["product", "total"]
    assert result.rows == [["p0", 1.5 * sum(range(3, 51, 3))], ["p1", 1.5 * sum(range(1, 51, 3))], ["p2", 1.5 * sum(range(2, 51, 3))]]
    assert not result.truncated
    assert result.to_json()["row_count"] == 3


def test_cte_and_window_functions(db_path: Path) -> None:
    sql = (
        "WITH t AS (SELECT product, revenue FROM dataset WHERE id <= 6) "
        "SELECT product, revenue, RANK() OVER (ORDER BY revenue DESC) AS r FROM t ORDER BY r LIMIT 2"
    )
    result = run_validated(db_path, sql)
    assert result.rows == [["p0", 9.0, 1], ["p2", 7.5, 2]]


def test_row_limit_and_truncation_flag(db_path: Path) -> None:
    result = run_validated(db_path, "SELECT id FROM dataset ORDER BY id", max_rows=10)
    assert [r[0] for r in result.rows] == list(range(1, 11))
    assert result.truncated is True
    exact = run_validated(db_path, "SELECT id FROM dataset", max_rows=50)
    assert exact.row_count == 50 and exact.truncated is False


def test_inner_limit_still_respected(db_path: Path) -> None:
    assert run_validated(db_path, "SELECT id FROM dataset LIMIT 3", max_rows=10).row_count == 3


def test_timeout_stops_long_queries(db_path: Path) -> None:
    sql = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT COUNT(*) FROM c"
    with pytest.raises(QueryTimeoutError, match="longer than"):
        run_validated(db_path, sql, timeout=0.2)


def test_malformed_sql_returns_safe_error(db_path: Path) -> None:
    with pytest.raises(QueryExecutionError, match="no such column"):
        run_validated(db_path, "SELECT missing_column FROM dataset")
    with pytest.raises(QueryExecutionError):
        run(db_path, "SELEC nonsense")


def test_errors_do_not_reveal_internal_table_name(db_path: Path) -> None:
    with pytest.raises(QueryExecutionError) as info:
        run(db_path, f'SELECT nope FROM "{TABLE}"')
    assert TABLE not in str(info.value)


# ------------------------------------------------------------------ validator bypassed


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM users",
        f'SELECT * FROM "{OTHER}"',
        "SELECT * FROM sqlite_master",
        "SELECT * FROM sqlite_schema",
        f'SELECT * FROM "{TABLE}" UNION ALL SELECT email, password_hash, 1 FROM users',
        f'SELECT (SELECT secret FROM "{OTHER}") FROM "{TABLE}"',
        "SELECT * FROM pragma_table_info('users')",
        "SELECT load_extension('evil')",
        "SELECT sqlite_version()",
    ],
)
def test_authorizer_denies_everything_but_the_dataset_table(db_path: Path, sql: str) -> None:
    with pytest.raises(QueryExecutionError):
        run(db_path, sql)


@pytest.mark.parametrize(
    "statement",
    [
        f'INSERT INTO "{TABLE}" VALUES (999, "x", 1)',
        f'UPDATE "{TABLE}" SET revenue = 0',
        f'DELETE FROM "{TABLE}"',
        f'DROP TABLE "{TABLE}"',
        "DROP TABLE users",
        "CREATE TABLE evil (x)",
        "CREATE TEMP TABLE evil (x)",
        f'ALTER TABLE "{TABLE}" ADD COLUMN x',
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA writable_schema = ON",
        "PRAGMA query_only = OFF",
        "VACUUM",
    ],
)
def test_connection_cannot_write_even_without_validation(db_path: Path, statement: str) -> None:
    conn = open_read_only_connection(db_path, TABLE)
    try:
        with pytest.raises(sqlite3.Error):
            conn.execute(statement)
            conn.commit()
    finally:
        conn.close()
    assert _row_count(db_path, TABLE) == 50
    assert _row_count(db_path, "users") == 1


def test_read_only_even_without_authorizer(db_path: Path) -> None:
    """mode=ro on its own already prevents writes (defence in depth)."""
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(f'DELETE FROM "{TABLE}"')
    finally:
        conn.close()
    assert _row_count(db_path, TABLE) == 50


def test_rejects_invalid_table_name(db_path: Path) -> None:
    with pytest.raises(ValueError):
        execute_read_only(db_path, "users", "SELECT 1", max_rows=1, timeout_seconds=1)


def test_missing_database(tmp_path: Path) -> None:
    with pytest.raises(QueryExecutionError):
        execute_read_only(tmp_path / "nope.db", TABLE, "SELECT 1", max_rows=1, timeout_seconds=1)
    assert not (tmp_path / "nope.db").exists()  # read-only mode never creates the file
