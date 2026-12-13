"""Static validation of AI-generated SQL before it is executed.

This is the first of two independent safety layers (the second is the
read-only, authorizer-restricted connection in ``query_executor``). The AI is
told the dataset table is called ``dataset``; this module parses the SQL with
sqlglot (SQLite dialect) and only accepts it when:

* it is exactly one statement;
* that statement is a SELECT (optionally with CTEs or UNION/INTERSECT/EXCEPT);
* it contains no data-changing, schema-changing or administrative syntax
  (INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/PRAGMA/ATTACH/VACUUM/...);
* every table it reads is ``dataset`` or a CTE defined in the same query, so
  SQLite system tables, application tables and other datasets are unreachable;
* it calls no functions that touch files, extensions or SQLite internals, and
  uses no table-valued functions;
* it uses restricted columns (text whose number or date format could not be
  confirmed, identifiers) only in ways that cannot produce a wrong number — see
  ``sql_restrictions``.

The accepted query is re-generated from the parsed tree (so what runs is
exactly what was checked) with ``dataset`` replaced by the real table name.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from app.services.sql_restrictions import (
    RestrictedColumnError,
    check_restricted_columns,
)

DATASET_ALIAS = "dataset"
MAX_SQL_LENGTH = 10_000

# Functions that read/write files, load code, expose internals or can allocate
# arbitrarily large values. Compared case-insensitively.
BLOCKED_FUNCTIONS = frozenset(
    {
        "load_extension",
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
        "zeroblob",
        "randomblob",
    }
)
BLOCKED_FUNCTION_PREFIXES = ("sqlite_", "pragma_")

_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Merge",
    "LoadData",
    "Copy",
    "Analyze",
)
_FORBIDDEN_NODES = tuple(getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name))
_TABLE_NAME_RE = re.compile(r"^ds_[0-9a-f]{32}$")


class SQLValidationError(Exception):
    """The SQL was rejected. The message is safe to show and to send back to the AI."""


@dataclass(frozen=True)
class ValidatedQuery:
    display_sql: str  # normalized SQL using the `dataset` alias (shown to the user)
    executable_sql: str  # same query, reading the real dataset table


def is_blocked_function(name: str) -> bool:
    lowered = name.lower()
    return lowered in BLOCKED_FUNCTIONS or lowered.startswith(BLOCKED_FUNCTION_PREFIXES)


_LEADING_NAME_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _function_names(node: exp.Func) -> set[str]:
    """Names a function node may run as: its parsed name and the name it renders to in SQLite.

    sqlglot normalizes some functions into typed nodes (e.g. sqlite_version() ->
    CurrentVersion), so checking only the parsed name could miss them.
    """
    names = {node.name if isinstance(node, exp.Anonymous) else node.sql_name()}
    rendered = _LEADING_NAME_RE.match(node.sql(dialect="sqlite"))
    if rendered:
        names.add(rendered.group(1))
    return {n for n in names if n}


def _parse_single_statement(sql: str) -> exp.Expression:
    if not sql or not sql.strip():
        raise SQLValidationError("The query is empty.")
    if len(sql) > MAX_SQL_LENGTH:
        raise SQLValidationError(f"The query is longer than {MAX_SQL_LENGTH} characters.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except (ParseError, TokenError) as exc:
        raise SQLValidationError(f"The query could not be parsed: {str(exc).splitlines()[0]}") from exc
    if len(statements) != 1:
        raise SQLValidationError("Exactly one SQL statement is allowed.")
    return statements[0]


def _check_statement_type(root: exp.Expression) -> None:
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        raise SQLValidationError("Only SELECT queries are allowed.")
    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SQLValidationError(f"{type(node).__name__.upper()} is not allowed; only read-only SELECT queries are.")


def _cte_names(root: exp.Expression) -> set[str]:
    names = set()
    for cte in root.find_all(exp.CTE):
        name = cte.alias_or_name.lower()
        if name == DATASET_ALIAS or name.startswith(("sqlite_", "ds_")):
            raise SQLValidationError(f"A CTE may not be named {cte.alias_or_name!r}.")
        names.add(name)
    return names


def _check_tables(root: exp.Expression, cte_names: set[str]) -> None:
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SQLValidationError("Table-valued functions are not allowed; query the `dataset` table.")
        if table.args.get("db") or table.args.get("catalog"):
            raise SQLValidationError("Schema-qualified table names are not allowed; query the `dataset` table.")
        name = table.name.lower()
        if name != DATASET_ALIAS and name not in cte_names:
            raise SQLValidationError(f"Unknown table {table.name!r}. The only available table is `dataset`.")


def _check_functions(root: exp.Expression) -> None:
    for func in root.find_all(exp.Func):
        for name in _function_names(func):
            if is_blocked_function(name):
                raise SQLValidationError(f"The function {name.lower()}() is not allowed.")


def _rewrite_tables(root: exp.Expression, table_name: str, cte_names: set[str]) -> exp.Expression:
    def transform(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Table) and node.name.lower() == DATASET_ALIAS and node.name.lower() not in cte_names:
            alias = node.args.get("alias") or exp.TableAlias(this=exp.to_identifier(DATASET_ALIAS))
            return exp.Table(this=exp.to_identifier(table_name, quoted=True), alias=alias.copy())
        return node

    return root.copy().transform(transform)


def validate_query(
    sql: str,
    table_name: str,
    restricted_columns: Mapping[str, str] | Iterable[str] | None = None,
) -> ValidatedQuery:
    """Validate AI-generated SQL for the dataset stored in ``table_name``.

    ``restricted_columns`` maps column name -> "strict" | "identifier".
    """
    if not _TABLE_NAME_RE.fullmatch(table_name):
        raise ValueError(f"Invalid dataset table name: {table_name!r}")

    root = _parse_single_statement(sql)
    _check_statement_type(root)
    cte_names = _cte_names(root)
    _check_tables(root, cte_names)
    _check_functions(root)
    try:
        check_restricted_columns(root, restricted_columns or {})
    except RestrictedColumnError as exc:
        raise SQLValidationError(str(exc)) from exc

    display_sql = root.sql(dialect="sqlite", comments=False)
    executable_sql = _rewrite_tables(root, table_name, cte_names).sql(dialect="sqlite", comments=False)
    return ValidatedQuery(display_sql=display_sql, executable_sql=executable_sql)
