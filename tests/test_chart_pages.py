"""Charts on the analysis page: rendering, escaping, history and isolation."""

import json
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.models import AnalysisHistory
from tests.fakes import FakeProvider, sql
from tests.helpers import SALES_CSV
from tests.test_datasets_api import dataset_id_from, upload

REVENUE_BY_PRODUCT = (
    "SELECT product, SUM(units_sold * unit_price) AS revenue FROM dataset GROUP BY product ORDER BY revenue DESC"
)
CHART_JSON_RE = re.compile(r'<script type="application/json" class="chart-data">(.*?)</script>', re.S)


@pytest.fixture
def provider(app: FastAPI) -> FakeProvider:
    fake = FakeProvider()
    app.state.ai_provider = fake
    return fake


def _ask(client: TestClient, dataset_id: int, question: str = "Revenue by product?") -> None:
    response = client.post(f"/datasets/{dataset_id}/analyze", data={"question": question}, follow_redirects=False)
    assert response.status_code == 303


def _charts(html: str) -> list[dict]:
    return [json.loads(block) for block in CHART_JSON_RE.findall(html)]


def test_bar_chart_rendered_with_data_block(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql(REVENUE_BY_PRODUCT)]
    provider.explanation = {
        "explanation": "Gadget leads.",
        "chart": {"type": "bar", "label_column": "product", "value_columns": ["revenue"], "title": "Revenue by product"},
    }
    _ask(auth_client, dataset_id)
    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text

    charts = _charts(page)
    assert len(charts) == 1
    spec = charts[0]
    assert spec["type"] == "bar" and spec["source"] == "ai"
    assert spec["labels"] == ["Gadget", "Gizmo", "Widget"]
    assert spec["datasets"][0]["data"] == [40.0, 33.25, 25.0]
    # Same numbers as the results table, which stays as the accessible view.
    assert "<th>revenue</th>" in page
    assert 'role="img"' in page and "Bar chart of Revenue by Product, 3 bars" in page
    assert "/static/js/vendor/chart.umd.min.js" in page and "/static/js/charts.js" in page
    assert "cdn" not in page.lower()


def test_values_cannot_break_out_of_the_json_block(auth_client: TestClient, provider: FakeProvider) -> None:
    evil = "</script><script>alert(1)</script>"
    csv = f"name,score\n{evil},1\n\"<img src=x onerror=alert(2)>\",2\nplain,3\n".encode()
    dataset_id = dataset_id_from(upload(auth_client, "evil.csv", csv))
    provider.sql_replies = [sql("SELECT name, score FROM dataset ORDER BY score")]
    provider.explanation = {
        "explanation": "Scores.",
        "chart": {"type": "bar", "label_column": "name", "value_columns": ["score"], "title": evil},
    }
    _ask(auth_client, dataset_id)
    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text

    assert "<script>alert(1)</script>" not in page
    assert "<img src=x" not in page
    # Exactly one data block, and it still parses to the original strings.
    spec = _charts(page)[0]
    assert spec["labels"][0] == evil
    assert spec["title"] == evil


def test_no_chart_and_no_chart_scripts_for_single_value(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql("SELECT COUNT(*) AS orders FROM dataset")]
    _ask(auth_client, dataset_id, "How many orders?")
    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text
    assert _charts(page) == []
    assert "chart.umd.min.js" not in page


def test_history_items_keep_their_charts(auth_client: TestClient, provider: FakeProvider) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [
        sql(REVENUE_BY_PRODUCT),
        sql("SELECT region, SUM(units_sold) AS units FROM dataset GROUP BY region ORDER BY region"),
    ]
    _ask(auth_client, dataset_id, "Revenue by product?")
    _ask(auth_client, dataset_id, "Units by region?")
    charts = _charts(auth_client.get(f"/datasets/{dataset_id}/analyze").text)
    assert [c["x_title"] for c in charts] == ["Region", "Product"]  # newest first


def test_tampered_stored_spec_renders_no_chart(auth_client: TestClient, provider: FakeProvider, app: FastAPI) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql(REVENUE_BY_PRODUCT)]
    _ask(auth_client, dataset_id)
    with app.state.databases.session_factory() as db:
        entry = db.scalar(select(AnalysisHistory))
        entry.chart_spec = {"type": "bar", "labels": ["x"], "datasets": [{"label": "y", "data": ["alert(1)"]}]}
        db.commit()
    page = auth_client.get(f"/datasets/{dataset_id}/analyze").text
    assert _charts(page) == []
    assert "Gadget" in page  # the table is still shown


def test_other_users_cannot_see_charts(auth_client: TestClient, provider: FakeProvider, make_client) -> None:
    dataset_id = dataset_id_from(upload(auth_client, "sales.csv", SALES_CSV))
    provider.sql_replies = [sql(REVENUE_BY_PRODUCT)]
    _ask(auth_client, dataset_id)
    bob = make_client("bob@example.com")
    assert bob.get(f"/datasets/{dataset_id}/analyze").status_code == 404


def test_static_chart_assets_served(client: TestClient) -> None:
    for path in ("/static/js/charts.js", "/static/js/vendor/chart.umd.min.js"):
        assert client.get(path).status_code == 200
