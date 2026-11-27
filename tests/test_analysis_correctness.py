"""End-to-end correctness of NL -> SQL answers on a realistic sales dataset.

The AI is replaced by canned SQL (what a correct model should write for each
question). Each answer goes through the real pipeline: validation, read-only
execution on the uploaded table, result capture. The answer is then compared
with the same figure computed independently with pandas from the source data.
"""

import json
import re
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Databases
from app.models import Dataset, User
from app.services.analysis_pipeline import PipelineConfig, build_schema_context, run_analysis
from app.services.dataset_service import create_dataset
from app.services.profile_service import dataset_columns, get_or_create_profile
from tests.fakes import FakeProvider, cannot, sql

PRODUCTS = {"Laptop": ("Electronics", 950.0), "Phone": ("Electronics", 620.0), "Desk": ("Furniture", 310.0),
            "Chair": ("Furniture", 145.0), "Monitor": ("Electronics", 230.0)}
REGIONS = ["North", "South", "East", "West"]


def _sales_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 240
    products = rng.choice(list(PRODUCTS), n)
    units = rng.integers(1, 12, n)
    price = np.array([PRODUCTS[p][1] for p in products]) * rng.choice([0.9, 1.0, 1.1], n)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 366, n), unit="D")
    rating = rng.integers(1, 6, n).astype(float)
    rating[rng.random(n) < 0.15] = np.nan
    return pd.DataFrame(
        {
            "Order ID": np.arange(1001, 1001 + n),
            "Order Date": dates.strftime("%Y-%m-%d"),
            "Product": products,
            "Category": [PRODUCTS[p][0] for p in products],
            "Region": rng.choice(REGIONS, n),
            "Units": units,
            "Unit Price": price.round(2),
            "Revenue": (units * price.round(2)).round(2),
            "Returned": rng.random(n) < 0.08,
            "Customer Rating": rating,
        }
    )


SOURCE = _sales_frame()


@pytest.fixture
def databases(settings: Settings) -> Iterator[Databases]:
    dbs = Databases(settings.app_database_path, settings.datasets_database_path)
    dbs.create_tables()
    yield dbs
    dbs.dispose()


@pytest.fixture
def dataset_env(databases: Databases, settings: Settings):
    db: Session = databases.session_factory()
    user = User(email="analyst@example.com", password_hash="x")
    db.add(user)
    db.commit()
    csv = SOURCE.to_csv(index=False, na_rep="").replace("True", "true").replace("False", "false")
    dataset = create_dataset(db, databases.datasets_engine, user, "sales_2024.csv", csv.encode())
    profile = get_or_create_profile(db, databases.datasets_engine, dataset)
    schema = build_schema_context(dataset.row_count, dataset_columns(dataset), profile)
    yield {"dataset": dataset, "schema": schema, "settings": settings}
    db.close()


def _question_of(message: str) -> str:
    return json.loads(re.search(r"<question>\n(.*?)\n</question>", message, re.S).group(1))


def answer(env, question: str, replies: dict[str, dict] | list[dict]):
    if isinstance(replies, dict):
        provider = FakeProvider(sql_replies=lambda msg: replies[_question_of(msg)])
    else:
        provider = FakeProvider(sql_replies=list(replies))
    dataset: Dataset = env["dataset"]
    outcome = run_analysis(
        question,
        provider=provider,
        schema_context=env["schema"],
        db_path=env["settings"].datasets_database_path,
        table_name=dataset.table_name,
        config=PipelineConfig(max_corrections=2, max_rows=500, timeout_seconds=5, explanation_rows=50),
    )
    return outcome, provider


def ask(env, question: str, query: str):
    outcome, _ = answer(env, question, {question: sql(query)})
    assert outcome.status == "answered", outcome.error
    return outcome.result


# ------------------------------------------------------------------ schema is what the AI sees


def test_schema_uses_sanitized_names_and_types(dataset_env) -> None:
    types = {c["name"]: c["type"] for c in dataset_env["schema"]["columns"]}
    assert types == {
        "order_id": "integer", "order_date": "datetime", "product": "text", "category": "text",
        "region": "text", "units": "integer", "unit_price": "float", "revenue": "float",
        "returned": "boolean", "customer_rating": "float",  # written as 4.0 etc. because of missing values
    }


# ------------------------------------------------------------------ aggregations and ranking


def test_product_with_most_revenue(dataset_env) -> None:
    result = ask(
        dataset_env,
        "Which product generated the most revenue?",
        "SELECT product, ROUND(SUM(revenue), 2) AS total_revenue FROM dataset GROUP BY product ORDER BY total_revenue DESC LIMIT 1",
    )
    totals = SOURCE.groupby("Product")["Revenue"].sum()
    assert result.rows == [[totals.idxmax(), pytest.approx(round(totals.max(), 2))]]


def test_top_five_products_by_sales(dataset_env) -> None:
    result = ask(
        dataset_env,
        "Show me the five products with the highest sales.",
        "SELECT product, SUM(units) AS units_sold FROM dataset GROUP BY product ORDER BY units_sold DESC, product LIMIT 5",
    )
    expected = SOURCE.groupby("Product")["Units"].sum().reset_index().sort_values(["Units", "Product"], ascending=[False, True])
    assert result.rows == expected.head(5).values.tolist()


def test_count_sum_avg_min_max(dataset_env) -> None:
    result = ask(
        dataset_env,
        "Give me the count, total, average, smallest and largest order revenue.",
        "SELECT COUNT(*) AS orders, SUM(revenue) AS total, AVG(revenue) AS average, MIN(revenue) AS smallest, MAX(revenue) AS largest FROM dataset",
    )
    rev = SOURCE["Revenue"]
    assert result.rows[0] == [len(rev), pytest.approx(rev.sum()), pytest.approx(rev.mean()), rev.min(), rev.max()]


def test_group_by_region(dataset_env) -> None:
    result = ask(
        dataset_env,
        "How many units were sold in each region?",
        "SELECT region, SUM(units) AS units FROM dataset GROUP BY region ORDER BY region",
    )
    expected = SOURCE.groupby("Region")["Units"].sum()
    assert result.rows == [[region, int(units)] for region, units in expected.items()]


def test_rank_orders_within_region(dataset_env) -> None:
    result = ask(
        dataset_env,
        "What is the biggest order in each region?",
        "SELECT region, order_id, revenue FROM (SELECT region, order_id, revenue, "
        "ROW_NUMBER() OVER (PARTITION BY region ORDER BY revenue DESC, order_id) AS rn FROM dataset) WHERE rn = 1 ORDER BY region",
    )
    top = SOURCE.sort_values(["Revenue", "Order ID"], ascending=[False, True]).groupby("Region").head(1).sort_values("Region")
    assert result.rows == top[["Region", "Order ID", "Revenue"]].values.tolist()


# ------------------------------------------------------------------ filtering


def test_filtering_with_conditions(dataset_env) -> None:
    result = ask(
        dataset_env,
        "How many North region orders had more than 5 units?",
        "SELECT COUNT(*) AS orders FROM dataset WHERE region = 'North' AND units > 5",
    )
    assert result.rows == [[int(((SOURCE["Region"] == "North") & (SOURCE["Units"] > 5)).sum())]]


def test_case_insensitive_match(dataset_env) -> None:
    result = ask(
        dataset_env,
        "How much revenue came from laptops?",
        "SELECT ROUND(SUM(revenue), 2) AS revenue FROM dataset WHERE LOWER(product) = 'laptop'",
    )
    assert result.rows == [[pytest.approx(round(SOURCE.loc[SOURCE["Product"] == "Laptop", "Revenue"].sum(), 2))]]


def test_boolean_filter(dataset_env) -> None:
    result = ask(dataset_env, "How many orders were returned?", "SELECT COUNT(*) AS returned_orders FROM dataset WHERE returned = 1")
    assert result.rows == [[int(SOURCE["Returned"].sum())]]


# ------------------------------------------------------------------ dates


def test_average_monthly_revenue(dataset_env) -> None:
    result = ask(
        dataset_env,
        "What was the average monthly revenue?",
        "SELECT AVG(month_total) AS avg_monthly_revenue FROM "
        "(SELECT strftime('%Y-%m', order_date) AS month, SUM(revenue) AS month_total FROM dataset GROUP BY month)",
    )
    monthly = SOURCE.groupby(SOURCE["Order Date"].str[:7])["Revenue"].sum()
    assert result.rows == [[pytest.approx(monthly.mean())]]


def test_month_with_highest_sales(dataset_env) -> None:
    result = ask(
        dataset_env,
        "Which month had the highest sales?",
        "SELECT strftime('%Y-%m', order_date) AS month, SUM(revenue) AS revenue FROM dataset GROUP BY month ORDER BY revenue DESC LIMIT 1",
    )
    monthly = SOURCE.groupby(SOURCE["Order Date"].str[:7])["Revenue"].sum()
    assert result.rows == [[monthly.idxmax(), pytest.approx(monthly.max())]]


def test_date_range_filter(dataset_env) -> None:
    result = ask(
        dataset_env,
        "What was total revenue in the first quarter of 2024?",
        "SELECT SUM(revenue) AS q1_revenue FROM dataset WHERE order_date BETWEEN '2024-01-01' AND '2024-03-31'",
    )
    q1 = SOURCE[(SOURCE["Order Date"] >= "2024-01-01") & (SOURCE["Order Date"] <= "2024-03-31")]
    assert result.rows == [[pytest.approx(q1["Revenue"].sum())]]


def test_orders_per_weekday(dataset_env) -> None:
    result = ask(
        dataset_env,
        "How many orders were placed on each day of the week?",
        "SELECT CAST(strftime('%w', order_date) AS INTEGER) AS weekday, COUNT(*) AS orders FROM dataset GROUP BY weekday ORDER BY weekday",
    )
    # pandas: Monday=0; SQLite %w: Sunday=0
    weekday = (pd.to_datetime(SOURCE["Order Date"]).dt.dayofweek + 1) % 7
    assert result.rows == [[int(d), int(c)] for d, c in weekday.value_counts().sort_index().items()]


# ------------------------------------------------------------------ category comparisons and missing values


def test_compare_categories(dataset_env) -> None:
    result = ask(
        dataset_env,
        "Compare average order revenue between categories.",
        "SELECT category, AVG(revenue) AS avg_revenue, COUNT(*) AS orders FROM dataset GROUP BY category ORDER BY category",
    )
    grouped = SOURCE.groupby("Category")["Revenue"].agg(["mean", "count"])
    assert result.rows == [[cat, pytest.approx(row["mean"]), int(row["count"])] for cat, row in grouped.iterrows()]


def test_missing_values_are_null(dataset_env) -> None:
    result = ask(
        dataset_env,
        "What is the average customer rating, and how many orders have no rating?",
        "SELECT AVG(customer_rating) AS avg_rating, SUM(customer_rating IS NULL) AS unrated FROM dataset",
    )
    rating = SOURCE["Customer Rating"]
    assert result.rows == [[pytest.approx(rating.mean()), int(rating.isna().sum())]]


# ------------------------------------------------------------------ unanswerable, ambiguous, wrong columns


def test_question_about_missing_column_is_declined(dataset_env) -> None:
    outcome, provider = answer(
        dataset_env,
        "Which salesperson closed the most deals?",
        [cannot("The dataset has no salesperson column.")],
    )
    assert outcome.status == "unanswerable"
    assert "salesperson" in outcome.explanation
    assert provider.explanation_calls == []


def test_ambiguous_question_is_declined(dataset_env) -> None:
    outcome, _ = answer(dataset_env, "Is it good?", [cannot("Please say which measure and what you would compare it to.")])
    assert outcome.status == "unanswerable"


def test_invented_column_is_corrected(dataset_env) -> None:
    outcome, provider = answer(
        dataset_env,
        "What was the total profit?",
        [sql("SELECT SUM(profit) FROM dataset"), cannot("There is no profit or cost column, only revenue.")],
    )
    assert outcome.status == "unanswerable"
    assert "no such column: profit" in outcome.attempts[0].error
    assert "previous_attempts" in provider.sql_calls[1].user_message


def test_invented_column_never_corrected_fails_honestly(dataset_env) -> None:
    outcome, provider = answer(dataset_env, "What was the total profit?", [sql("SELECT SUM(profit) FROM dataset")] * 3)
    assert outcome.status == "failed"
    assert outcome.result is None and outcome.explanation is None
    assert provider.explanation_calls == []


def test_explanation_receives_exact_figures(dataset_env) -> None:
    outcome, provider = answer(
        dataset_env,
        "What is the total number of units sold?",
        {"What is the total number of units sold?": sql("SELECT SUM(units) AS total_units FROM dataset")},
    )
    payload = json.loads(re.search(r"<result>\n(.*?)\n</result>", provider.explanation_calls[0].user_message, re.S).group(1))
    assert payload["rows"] == [[int(SOURCE["Units"].sum())]]
    assert outcome.result.rows == payload["rows"]


# ------------------------------------------------------------------ charts match the data


def chart_for(env, question: str, query: str, suggestion: dict | None):
    explanation = {"explanation": "See the chart."}
    if suggestion is not None:
        explanation["chart"] = suggestion
    provider = FakeProvider(sql_replies=[sql(query)], explanation=explanation)
    outcome = run_analysis(
        question,
        provider=provider,
        schema_context=env["schema"],
        db_path=env["settings"].datasets_database_path,
        table_name=env["dataset"].table_name,
        config=PipelineConfig(max_corrections=0, max_rows=500, timeout_seconds=5, explanation_rows=50),
    )
    assert outcome.status == "answered", outcome.error
    return outcome.chart


def test_bar_chart_compares_revenue_across_products(dataset_env) -> None:
    spec = chart_for(
        dataset_env,
        "Compare revenue across products.",
        "SELECT product, ROUND(SUM(revenue), 2) AS revenue FROM dataset GROUP BY product ORDER BY revenue DESC",
        {"type": "bar", "label_column": "product", "value_columns": ["revenue"], "title": "Revenue by product"},
    )
    expected = SOURCE.groupby("Product")["Revenue"].sum().round(2).sort_values(ascending=False)
    assert spec.type == "bar" and spec.source == "ai"
    assert spec.labels == list(expected.index)
    assert spec.datasets[0].data == pytest.approx(list(expected.values))


def test_line_chart_of_monthly_revenue_is_chronological(dataset_env) -> None:
    spec = chart_for(
        dataset_env,
        "How did revenue change month by month?",
        # Deliberately newest-first: the chart must still run left to right in time.
        "SELECT strftime('%Y-%m', order_date) AS month, ROUND(SUM(revenue), 2) AS revenue "
        "FROM dataset GROUP BY month ORDER BY month DESC",
        {"type": "line", "label_column": "month", "value_columns": ["revenue"], "title": "Monthly revenue"},
    )
    months = pd.to_datetime(SOURCE["Order Date"]).dt.strftime("%Y-%m")
    expected = SOURCE.groupby(months)["Revenue"].sum().round(2).sort_index()
    assert spec.type == "line"
    assert spec.labels == list(expected.index)
    assert spec.datasets[0].data == pytest.approx(list(expected.values))


def test_pie_chart_of_revenue_share_by_region(dataset_env) -> None:
    spec = chart_for(
        dataset_env,
        "What share of revenue does each region contribute?",
        "SELECT region, ROUND(SUM(revenue), 2) AS revenue FROM dataset GROUP BY region ORDER BY revenue DESC",
        {"type": "pie", "label_column": "region", "value_columns": ["revenue"], "title": "Revenue share by region"},
    )
    expected = SOURCE.groupby("Region")["Revenue"].sum().round(2).sort_values(ascending=False)
    assert spec.type == "pie"
    assert spec.labels == list(expected.index)
    assert sum(spec.datasets[0].data) == pytest.approx(SOURCE["Revenue"].sum(), abs=0.05)


def test_pie_suggestion_for_too_many_parts_becomes_bar(dataset_env) -> None:
    # 12 months is far too many slices for a pie; the builder draws bars instead.
    spec = chart_for(
        dataset_env,
        "Revenue share by month?",
        "SELECT strftime('%m', order_date) AS month_number, COUNT(*) AS orders FROM dataset GROUP BY month_number",
        {"type": "pie", "label_column": "month_number", "value_columns": ["orders"], "title": ""},
    )
    assert spec.type in ("bar", "line") and spec.source == "auto"
    assert sum(spec.datasets[0].data) == len(SOURCE)


def test_category_comparison_with_two_series(dataset_env) -> None:
    spec = chart_for(
        dataset_env,
        "Compare orders and units by category.",
        "SELECT category, COUNT(*) AS orders, SUM(units) AS units FROM dataset GROUP BY category ORDER BY category",
        None,  # no suggestion: heuristic chooses
    )
    grouped = SOURCE.groupby("Category").agg(orders=("Order ID", "count"), units=("Units", "sum")).sort_index()
    assert spec.type == "bar" and spec.source == "auto"
    assert [d.label for d in spec.datasets] == ["Orders", "Units"]
    assert spec.datasets[0].data == list(map(float, grouped["orders"]))
    assert spec.datasets[1].data == list(map(float, grouped["units"]))
