import pytest

from app.services.sql_validator import SQLValidationError, validate_query

TABLE = "ds_" + "a" * 32
OTHER = "ds_" + "b" * 32


# ------------------------------------------------------------------ accepted


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM dataset",
        "select product, sum(revenue) as total from dataset group by product order by total desc limit 5",
        "SELECT COUNT(*) FROM dataset WHERE region = 'North' AND units > 3",
        "SELECT strftime('%Y-%m', order_date) AS month, SUM(revenue) FROM dataset GROUP BY month",
        "WITH t AS (SELECT region, SUM(revenue) AS r FROM dataset GROUP BY region) SELECT * FROM t ORDER BY r DESC",
        "SELECT * FROM dataset WHERE product IN (SELECT product FROM dataset GROUP BY product HAVING COUNT(*) > 1)",
        "SELECT region FROM dataset UNION SELECT product FROM dataset",
        "SELECT d.region, AVG(d.revenue) FROM dataset AS d GROUP BY d.region",
        "SELECT dataset.region FROM dataset",
        "SELECT a.region, b.product FROM dataset a JOIN dataset b ON a.order_id = b.order_id",
        "SELECT product, RANK() OVER (ORDER BY revenue DESC) FROM dataset",
        "SELECT * FROM dataset;",
        "SELECT * FROM dataset -- trailing comment",
        'SELECT "Units Sold" FROM "dataset"',
    ],
)
def test_accepts_read_only_queries(sql: str) -> None:
    result = validate_query(sql, TABLE)
    assert f'"{TABLE}"' in result.executable_sql
    assert "dataset" in result.display_sql.lower()


def test_rewrites_table_and_keeps_alias() -> None:
    result = validate_query("SELECT d.x FROM dataset AS d", TABLE)
    assert result.executable_sql == f'SELECT d.x FROM "{TABLE}" AS d'
    unaliased = validate_query("SELECT dataset.x FROM dataset", TABLE)
    assert unaliased.executable_sql == f'SELECT dataset.x FROM "{TABLE}" AS dataset'


def test_comments_are_stripped_from_executed_sql() -> None:
    result = validate_query("SELECT x /* note */ FROM dataset -- end", TABLE)
    assert "--" not in result.executable_sql and "/*" not in result.executable_sql


# ------------------------------------------------------------------ rejected


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("INSERT INTO dataset VALUES (1)", "Only SELECT"),
        ("UPDATE dataset SET revenue = 0", "Only SELECT"),
        ("DELETE FROM dataset", "Only SELECT"),
        ("DROP TABLE dataset", "Only SELECT"),
        ("ALTER TABLE dataset ADD COLUMN x INT", "Only SELECT"),
        ("CREATE TABLE x AS SELECT * FROM dataset", "Only SELECT"),
        ("REPLACE INTO dataset VALUES (1)", "Only SELECT"),
        ("PRAGMA table_info(users)", "Only SELECT"),
        ("ATTACH DATABASE 'app.db' AS app", "Only SELECT"),
        ("DETACH DATABASE app", "Only SELECT"),
        ("VACUUM", "Only SELECT"),
        ("BEGIN TRANSACTION", "Only SELECT"),
        ("SELECT 1; DROP TABLE users", "Exactly one"),
        ("SELECT * FROM dataset; SELECT * FROM users", "Exactly one"),
        ("SELECT 1 /* hidden */; DELETE FROM dataset", "Exactly one"),
        ("SELECT * FROM sqlite_master", "Unknown table"),
        ("SELECT * FROM sqlite_schema", "Unknown table"),
        ("SELECT * FROM sqlite_temp_master", "Unknown table"),
        ("SELECT * FROM main.sqlite_master", "Schema-qualified"),
        ("SELECT * FROM users", "Unknown table"),
        ("SELECT email, password_hash FROM users", "Unknown table"),
        ("SELECT * FROM datasets", "Unknown table"),
        ("SELECT * FROM data_profiles", "Unknown table"),
        (f"SELECT * FROM {OTHER}", "Unknown table"),
        (f'SELECT * FROM "{TABLE}"', "Unknown table"),  # the real name must not be used directly
        ("SELECT * FROM dataset UNION SELECT email, 1 FROM users", "Unknown table"),
        ("SELECT * FROM dataset WHERE x IN (SELECT id FROM users)", "Unknown table"),
        ("SELECT (SELECT password_hash FROM users LIMIT 1) FROM dataset", "Unknown table"),
        ("SELECT * FROM dataset JOIN users ON 1=1", "Unknown table"),
        ("WITH u AS (SELECT * FROM users) SELECT * FROM u", "Unknown table"),
        ("WITH dataset AS (SELECT * FROM users) SELECT * FROM dataset", "CTE may not be named"),
        (f"WITH {OTHER} AS (SELECT 1) SELECT * FROM {OTHER}", "CTE may not be named"),
        ("WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master", "CTE may not be named"),
        ("SELECT * FROM pragma_table_info('users')", "Table-valued"),
        ("SELECT * FROM json_each('[1,2]')", "Table-valued"),
        ("SELECT load_extension('evil.dll')", "load_extension"),
        ("SELECT LOAD_EXTENSION('evil')", "not allowed"),
        ("SELECT readfile('C:/secrets.txt')", "readfile"),
        ("SELECT writefile('x', 'y')", "writefile"),
        ("SELECT randomblob(1000000000)", "randomblob"),
        ("SELECT zeroblob(1000000000)", "zeroblob"),
        ("SELECT sqlite_version()", "sqlite_version"),
        ("SELECT sqlite_source_id()", "sqlite_source_id"),
        ("SELECT * FROM dataset WHERE load_extension('x') IS NULL", "load_extension"),
        ("SELECT * FROM dataset WHERE", "could not be parsed"),
        ("SELEC * FROM dataset", "could not be parsed"),
        ("SELECT * FROM dataset WHERE x = 'unterminated", "could not be parsed"),
        ("SELECT 1 " + "+ 1 " * 3000, "longer than"),
    ],
)
def test_rejects_unsafe_or_invalid_queries(sql: str, message: str) -> None:
    with pytest.raises(SQLValidationError, match=message):
        validate_query(sql, TABLE)


def test_rejects_invalid_internal_table_name() -> None:
    with pytest.raises(ValueError):
        validate_query("SELECT 1", "users")
