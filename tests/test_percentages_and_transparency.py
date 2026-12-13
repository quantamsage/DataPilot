"""Percentages on a 0-100 scale, what the AI is told, and what the pages show."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app.schemas import ColumnInfo
from app.services import dataset_storage
from app.services.analysis_pipeline import (
    EXPLANATION_SYSTEM_PROMPT,
    SQL_SYSTEM_PROMPT,
    PipelineConfig,
    build_schema_context,
    run_analysis,
)
from app.services.file_parser import parse_upload
from app.services.profiling import build_profile
from app.services.sql_validator import SQLValidationError, validate_query
from tests.fakes import FakeProvider, sql

RATES_CSV = (
    b"region,rate_2023,rate_2024,budget\n"
    b"North,10%,12%,$500\n"
    b"South,25%,20%,$1200.50\n"
    b"East,12.5%,12.5%,$80\n"
)
CONFIG = PipelineConfig(max_corrections=1, max_rows=100, timeout_seconds=5, explanation_rows=50)


@pytest.fixture
def rates(tmp_path: Path) -> Iterator[dict]:
    db_path = tmp_path / "datasets.db"
    engine = create_engine(f"sqlite:///{db_path}")
    parsed = parse_upload("rates.csv", RATES_CSV)
    table = dataset_storage.new_table_name()
    dataset_storage.create_table(engine, table, parsed.columns, parsed.dataframe)
    engine.dispose()
    columns = [
        ColumnInfo(
            column_name=c.column_name, original_name=c.original_name, detected_type=c.detected_type,
            unit=c.unit, interpretation=c.interpretation,
        )
        for c in parsed.columns
    ]
    schema = build_schema_context(len(parsed.dataframe), columns, build_profile(parsed.dataframe, columns))
    yield {"db_path": db_path, "table": table, "schema": schema, "parsed": parsed}


def _run(env: dict, query: str, provider: FakeProvider | None = None):
    provider = provider or FakeProvider(sql_replies=[sql(query)])
    return run_analysis(
        "q", provider=provider, schema_context=env["schema"], db_path=env["db_path"],
        table_name=env["table"], config=CONFIG, restricted_columns={},
    ), provider


def test_percentages_are_stored_on_a_0_to_100_scale(rates) -> None:
    frame = rates["parsed"].dataframe
    assert frame["rate_2023"].tolist() == [10.0, 25.0, 12.5]  # not 0.1, 0.25, 0.125
    assert {c.column_name: c.unit for c in rates["parsed"].columns}["rate_2023"] == "%"


def test_ten_percent_of_500_is_50(rates) -> None:
    outcome, _ = _run(rates, "SELECT budget * rate_2023 / 100 AS amount FROM dataset WHERE region = 'North'")
    assert outcome.status == "answered"
    assert outcome.result.rows == [[50.0]]


def test_percentage_points_differ_from_relative_change(rates) -> None:
    outcome, _ = _run(
        rates,
        "SELECT region, rate_2024 - rate_2023 AS change_pct_points, "
        "(rate_2024 - rate_2023) * 100.0 / rate_2023 AS change_pct FROM dataset ORDER BY region",
    )
    rows = {r[0]: (r[1], r[2]) for r in outcome.result.rows}
    assert rows["North"] == (2.0, 20.0)  # 10% -> 12%: 2 points, a 20% increase
    assert rows["South"] == (-5.0, -20.0)
    assert rows["East"] == (0.0, 0.0)


def test_sql_prompt_teaches_scale_units_and_restrictions() -> None:
    assert "10% of 500 is 500 * 10 / 100 = 50" in SQL_SYSTEM_PROMPT
    assert "percentage points" in SQL_SYSTEM_PROMPT and "relative change" in SQL_SYSTEM_PROMPT
    assert "never assume one" in SQL_SYSTEM_PROMPT  # "$" is not a country
    assert '"restricted": "text_only"' in SQL_SYSTEM_PROMPT
    assert 'set "answerable" to false' in SQL_SYSTEM_PROMPT
    assert "percentage points" in EXPLANATION_SYSTEM_PROMPT


def test_schema_context_carries_units_rules_and_originals(rates) -> None:
    by_name = {c["name"]: c for c in rates["schema"]["columns"]}
    assert by_name["rate_2023"]["unit"] == "%"
    assert by_name["budget"]["unit"] == "$"
    assert "decimal point" in by_name["budget"]["read_as"]
    assert by_name["budget_original"]["original_of"] == "budget"
    assert "unit" not in by_name["region"] and "restricted" not in by_name["region"]


def test_schema_context_marks_flagged_columns() -> None:
    parsed = parse_upload("r.csv", b'region,revenue\nA,"1,200"\nB,"3,450"\n')
    columns = [
        ColumnInfo(column_name=c.column_name, original_name=c.original_name, detected_type=c.detected_type,
                   unit=c.unit, interpretation=c.interpretation)
        for c in parsed.columns
    ]
    revenue = {c["name"]: c for c in build_schema_context(2, columns, None)["columns"]}["revenue"]
    assert revenue["restricted"] == "text_only"
    assert "1,200" in revenue["note"]


def test_explanation_receives_units(rates) -> None:
    outcome, provider = _run(rates, "SELECT SUM(budget) AS total FROM dataset")
    assert outcome.status == "answered"
    message = provider.explanation_calls[0].user_message
    assert "<units>" in message and '"budget": "$"' in message and '"rate_2023": "%"' in message


def test_mixed_currencies_cannot_be_summed() -> None:
    parsed = parse_upload("m.csv", "amount\n$100\n€200\nKSh 300\n".encode())
    column = parsed.columns[0]
    assert column.detected_type == "text" and column.interpretation["issue"] == "mixed_units"
    with pytest.raises(SQLValidationError):
        validate_query("SELECT SUM(amount) FROM dataset", "ds_" + "b" * 32, {column.column_name: column.restriction})


# --------------------------------------------------------------------- pages


def _upload(client: TestClient, content: bytes, **fields: str) -> int:
    response = client.post(
        "/datasets/upload", data={"name": "", **fields},
        files={"file": ("f.csv", content, "text/csv")}, follow_redirects=False,
    )
    assert response.status_code == 303, response.text
    return int(response.headers["location"].rsplit("/", 1)[1])


def test_detail_page_shows_units_and_how_values_were_read(auth_client: TestClient) -> None:
    dataset_id = _upload(auth_client, RATES_CSV)
    page = auth_client.get(f"/datasets/{dataset_id}").text
    assert "How values were read" in page
    assert "Read with decimal point, unit $" in page
    assert "uploaded text kept in <span class=\"mono\">budget_original</span>" in page
    assert "Uploaded text of <span class=\"mono\">budget</span>, unchanged" in page
    assert 'data-testid="flagged-columns"' not in page


def test_flagged_column_is_explained_on_every_page(auth_client: TestClient) -> None:
    dataset_id = _upload(auth_client, b'region,revenue\nA,"1,200"\nB,"3,450"\nC,"10,000"\n')
    detail = auth_client.get(f"/datasets/{dataset_id}").text
    assert 'data-testid="flagged-columns"' in detail
    assert "kept as text" in detail and "can mean two different numbers" in detail
    assert 'data-testid="flagged-columns"' in auth_client.get(f"/datasets/{dataset_id}/analyze").text
    quality = auth_client.get(f"/datasets/{dataset_id}/quality").text
    assert "Number format could not be confirmed in “revenue”" in quality
    assert "choose its number format" in quality


def test_upload_flash_counts_only_file_columns(auth_client: TestClient) -> None:
    response = auth_client.post(
        "/datasets/upload", data={"name": "", "number_format": "dot_decimal"},
        files={"file": ("f.csv", b'region,revenue\nA,"1,200"\n', "text/csv")}, follow_redirects=True,
    )
    assert "1 rows, 2 columns" in response.text  # revenue_original is not counted
