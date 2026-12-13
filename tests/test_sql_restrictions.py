"""Restricted columns: the validator, not the AI's instructions, stops arithmetic on unconfirmed text.

``revenue`` and ``price`` stand for columns kept as text because their format
could not be confirmed ("1,200"); ``account_no`` is an identifier column.
SQLite would otherwise read such text by numeric prefix: '1,200' + 0 = 1.
"""

import sqlite3

import pytest

from app.services.sql_validator import SQLValidationError, validate_query

TABLE = "ds_" + "a" * 32
RESTRICTED = {"revenue": "strict", "price": "strict", "account_no": "identifier"}


def _ok(sql: str) -> str:
    return validate_query(sql, TABLE, RESTRICTED).executable_sql


def _refused(sql: str) -> str:
    with pytest.raises(SQLValidationError) as info:
        validate_query(sql, TABLE, RESTRICTED)
    return str(info.value)


# --------------------------------------------------------------------- still allowed

ALLOWED = [
    "SELECT revenue FROM dataset",
    "SELECT * FROM dataset",
    "SELECT DISTINCT revenue FROM dataset",
    "SELECT region, revenue AS reported_revenue FROM dataset",
    "SELECT COUNT(revenue) FROM dataset",
    "SELECT COUNT(DISTINCT revenue) FROM dataset",
    "SELECT COUNT(*) FROM dataset WHERE revenue IS NULL",
    "SELECT COUNT(*) FROM dataset WHERE revenue IS NOT NULL",
    "SELECT revenue, COUNT(*) AS n FROM dataset GROUP BY revenue ORDER BY n DESC",
    "SELECT revenue, COUNT(*) FROM dataset GROUP BY 1",
    "SELECT LOWER(revenue), COUNT(*) FROM dataset GROUP BY LOWER(revenue)",
    "SELECT region FROM dataset WHERE revenue = '1,200'",
    "SELECT region FROM dataset WHERE '1,200' = revenue",
    "SELECT region FROM dataset WHERE revenue <> '1,200'",
    "SELECT region FROM dataset WHERE revenue IN ('1,200', '3,450')",
    "SELECT region FROM dataset WHERE revenue NOT IN ('1,200')",
    "SELECT region FROM dataset WHERE revenue LIKE '1,%'",
    "SELECT region FROM dataset WHERE TRIM(revenue) = '1,200'",
    "SELECT region FROM dataset WHERE revenue = price",
    "SELECT CASE revenue WHEN '1,200' THEN 'small' ELSE 'other' END AS label FROM dataset",
    "SELECT COALESCE(revenue, 'missing') AS revenue FROM dataset",
    "SELECT COUNT(*) OVER (PARTITION BY revenue) AS n FROM dataset",
    "WITH t AS (SELECT revenue FROM dataset) SELECT revenue, COUNT(*) FROM t GROUP BY revenue",
    "SELECT r FROM (SELECT revenue AS r FROM dataset)",
    "SELECT COUNT(*) FROM dataset WHERE EXISTS (SELECT revenue FROM dataset)",
    "SELECT region FROM dataset WHERE revenue IN (SELECT price FROM dataset)",
    "SELECT region, SUM(units) AS total FROM dataset GROUP BY region ORDER BY total DESC",  # other columns untouched
    "SELECT dataset.* FROM dataset",
    "SELECT d.revenue FROM dataset AS d WHERE d.revenue = '1,200'",
    "SELECT COUNT(revenue) AS n FROM dataset ORDER BY n",  # a count is an ordinary number
    "SELECT IIF(region = 'North', revenue, 'n/a') AS shown FROM dataset",
    # identifiers: labels may be sorted and used in MIN/MAX
    "SELECT account_no FROM dataset ORDER BY account_no",
    "SELECT MIN(account_no), MAX(account_no) FROM dataset",
    "SELECT account_no, COUNT(*) FROM dataset GROUP BY account_no ORDER BY 1",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_safe_uses_remain_available(sql: str) -> None:
    _ok(sql)


# --------------------------------------------------------------------- refused

REFUSED = [
    # aggregates
    "SELECT SUM(revenue) FROM dataset",
    "SELECT AVG(revenue) FROM dataset",
    "SELECT MIN(revenue) FROM dataset",
    "SELECT MAX(revenue) FROM dataset",
    "SELECT TOTAL(revenue) FROM dataset",
    "SELECT GROUP_CONCAT(revenue) FROM dataset",
    "SELECT region, SUM(revenue) FROM dataset GROUP BY region",
    # sorting
    "SELECT revenue FROM dataset ORDER BY revenue DESC",
    "SELECT revenue FROM dataset ORDER BY 1",
    "SELECT region, revenue FROM dataset ORDER BY 2 DESC",
    "SELECT * FROM dataset ORDER BY 3",
    "SELECT revenue AS r FROM dataset ORDER BY r",
    "SELECT region FROM dataset ORDER BY LOWER(revenue)",
    "SELECT ROW_NUMBER() OVER (ORDER BY revenue) FROM dataset",
    "SELECT revenue FROM dataset UNION SELECT price FROM dataset ORDER BY 1",
    # explicit casts and conversions
    "SELECT CAST(revenue AS INTEGER) FROM dataset",
    "SELECT SUM(CAST(revenue AS REAL)) FROM dataset",
    "SELECT SUM(CAST(REPLACE(revenue, ',', '') AS INTEGER)) FROM dataset",
    "SELECT REPLACE(revenue, ',', '') FROM dataset",
    "SELECT printf('%d', revenue) FROM dataset",
    "SELECT ABS(revenue) FROM dataset",
    "SELECT ROUND(revenue) FROM dataset",
    "SELECT LENGTH(revenue) FROM dataset",
    "SELECT json_extract(revenue, '$') FROM dataset",
    # arithmetic operators
    "SELECT revenue + 0 FROM dataset",
    "SELECT revenue * 1 FROM dataset",
    "SELECT revenue - 0 FROM dataset",
    "SELECT revenue / 1 FROM dataset",
    "SELECT revenue % 2 FROM dataset",
    "SELECT -revenue FROM dataset",
    "SELECT +revenue FROM dataset",
    "SELECT revenue || '' FROM dataset",
    "SELECT (revenue) + 0 FROM dataset",
    "SELECT LOWER(revenue) + 0 FROM dataset",
    "SELECT COALESCE(revenue, 0) + 1 FROM dataset",
    # numeric comparisons and literals
    "SELECT region FROM dataset WHERE revenue > 1000",
    "SELECT region FROM dataset WHERE revenue >= '1,000'",
    "SELECT region FROM dataset WHERE revenue < 5",
    "SELECT region FROM dataset WHERE revenue BETWEEN 1 AND 5",
    "SELECT region FROM dataset WHERE revenue = 1200",
    "SELECT region FROM dataset WHERE revenue IN (1200, 3450)",
    "SELECT region FROM dataset WHERE revenue = units",
    "SELECT region FROM dataset WHERE revenue",
    "SELECT region FROM dataset WHERE NOT revenue",
    "SELECT CASE revenue WHEN 1200 THEN 'a' END FROM dataset",
    "SELECT CASE WHEN revenue > 1000 THEN 'big' END FROM dataset",
    "SELECT region FROM dataset WHERE units IN (SELECT revenue FROM dataset)",
    "SELECT region FROM dataset WHERE revenue LIKE units",
    "SELECT region FROM dataset WHERE revenue IN (SELECT units FROM dataset)",
    "SELECT SUM(v) FROM (SELECT IIF(region = 'North', revenue, '0') AS v FROM dataset)",
    "WITH t AS (SELECT revenue FROM dataset) SELECT * FROM t ORDER BY 1",
    "SELECT SUM(revenue COLLATE NOCASE) FROM dataset",
    # nested and indirect routes
    "SELECT SUM(x) FROM (SELECT revenue AS x FROM dataset)",
    "SELECT SUM(revenue) FROM (SELECT * FROM dataset)",
    "SELECT SUM(x) FROM (SELECT * FROM (SELECT revenue AS x FROM dataset))",
    "WITH t AS (SELECT revenue AS x FROM dataset) SELECT SUM(x) FROM t",
    "WITH t(x) AS (SELECT revenue FROM dataset) SELECT SUM(x) FROM t",
    "WITH t(a, b) AS (SELECT * FROM dataset) SELECT SUM(b) FROM t",
    "WITH a AS (SELECT revenue AS x FROM dataset), b AS (SELECT x AS y FROM a) SELECT AVG(y) FROM b",
    "SELECT (SELECT revenue FROM dataset LIMIT 1) + 1",
    "SELECT SUM((SELECT revenue FROM dataset LIMIT 1))",
    "SELECT SUM(CASE WHEN region = 'North' THEN revenue END) FROM dataset",
    "SELECT SUM(CASE WHEN region = 'North' THEN revenue ELSE price END) FROM dataset",
    "SELECT SUM(IIF(region = 'North', revenue, '0')) FROM dataset",
    "SELECT SUM(COALESCE(revenue, price)) FROM dataset",
    "SELECT SUM(TRIM(revenue)) FROM dataset",
    "SELECT SUM(v) FROM (SELECT LOWER(revenue) AS v FROM dataset)",
    "SELECT * FROM (SELECT LOWER(revenue) FROM dataset)",  # unnamed: cannot be followed
    "SELECT SUM(revenue) FROM dataset AS d",
    'SELECT SUM("Revenue") FROM dataset',
    "SELECT SUM(dataset.revenue) FROM dataset",
    "SELECT x FROM dataset AS a JOIN dataset AS b ON a.revenue > b.revenue",
    # identifiers: still no arithmetic
    "SELECT SUM(account_no) FROM dataset",
    "SELECT account_no + 1 FROM dataset",
    "SELECT region FROM dataset WHERE account_no > 100",
]


@pytest.mark.parametrize("sql", REFUSED)
def test_unsafe_uses_are_refused(sql: str) -> None:
    message = _refused(sql)
    assert "cannot be used" in message or "alias" in message


def test_message_explains_what_is_allowed() -> None:
    message = _refused("SELECT SUM(revenue) FROM dataset")
    assert "“revenue”" in message
    assert "SUM()" in message
    assert "COUNT" in message and "GROUP BY" in message


def test_identifier_message_is_specific() -> None:
    assert "identifiers" in _refused("SELECT SUM(account_no) FROM dataset")


def test_without_restrictions_nothing_changes() -> None:
    validate_query("SELECT SUM(revenue) FROM dataset ORDER BY 1", TABLE)
    validate_query("SELECT SUM(revenue) FROM dataset", TABLE, {})


def test_restriction_names_are_case_insensitive() -> None:
    with pytest.raises(SQLValidationError):
        validate_query("SELECT SUM(REVENUE) FROM dataset", TABLE, {"Revenue": "strict"})


def test_iterable_of_names_means_strict() -> None:
    with pytest.raises(SQLValidationError):
        validate_query("SELECT account_no FROM dataset ORDER BY account_no", TABLE, ["account_no"])


# --------------------------------------------------------------------- the bug itself


def test_allowed_queries_never_read_text_as_numbers() -> None:
    """Run every allowed query on real SQLite: no result may come from numeric-prefix reading."""
    conn = sqlite3.connect(":memory:")
    conn.execute(f'CREATE TABLE "{TABLE}" (region TEXT, revenue TEXT, price TEXT, account_no TEXT, units INTEGER, x TEXT)')
    conn.executemany(
        f'INSERT INTO "{TABLE}" VALUES (?, ?, ?, ?, ?, ?)',
        [("North", "1,200", "1,200", "007", 1, "a"), ("South", "3,450", "9", "010", 2, "b"),
         ("East", "10,000", None, "100", 3, "c")],
    )
    numeric_prefixes = {1.0, 3.0, 10.0, 14.0}
    for sql in ALLOWED:
        for row in conn.execute(_ok(sql)).fetchall():
            for value in row:
                assert not (isinstance(value, float) and value in numeric_prefixes), (sql, row)
    # The original bug, for contrast: what SQLite does without the validator.
    assert conn.execute(f'SELECT SUM(revenue) FROM "{TABLE}"').fetchone() == (14.0,)
