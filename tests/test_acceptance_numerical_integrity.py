"""Phase 2 acceptance criteria, end to end.

Target: zero silent misinterpretations across these scenarios. Every column is
either converted to exactly the intended values or kept as text with a reason;
no scenario may produce a different number. This is a tested property of
these scenarios, not a guarantee for every possible spreadsheet.
"""

import locale
from decimal import Decimal

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.models import AnalysisHistory, Dataset
from app.services.interpretation import interpret_column
from tests.fakes import FakeProvider, sql

FLAG = "flagged"

# (description, values, options, expected): expected is a list of exact numbers/ISO dates,
# or (FLAG, issue), or ("identifier",).
SCENARIOS = [
    ("US grouping", ["1,234,567.89", "12.5"], {}, [1234567.89, 12.5]),
    ("EU grouping", ["1.234.567,89", "12,5"], {}, [1234567.89, 12.5]),
    ("Swiss apostrophe", ["1'234.50", "99.95"], {}, [1234.5, 99.95]),
    ("French spaces", ["1 234,50", "7,25"], {}, [1234.5, 7.25]),
    ("No-break space", ["1 234,5", "2,0"], {}, [1234.5, 2.0]),
    ("Comma decimal proven by one value", ["0,5", "1,25"], {}, [0.5, 1.25]),
    ("Decimal point, no grouping", ["1.5", "2.25", "3"], {}, [1.5, 2.25, 3.0]),
    ("Thousands only: ambiguous", ["1,200", "3,450", "10,000"], {}, (FLAG, "ambiguous_number_format")),
    ("EU thousands only: ambiguous", ["1.000", "2.500"], {}, (FLAG, "ambiguous_number_format")),
    ("Declared decimal point", ["1,200", "3,450", "10,000"], {"number_format": "dot_decimal"}, [1200, 3450, 10000]),
    ("Declared decimal comma", ["1.000", "2.500"], {"number_format": "comma_decimal"}, [1000, 2500]),
    ("Declared format contradicted", ["1,200", "1.5"], {"number_format": "comma_decimal"}, (FLAG, "contradictory_number_format")),
    ("Both separators as decimals", ["1,5", "2.5"], {}, (FLAG, "contradictory_number_format")),
    ("Accounting negative, ambiguous", ["(1,200)", "3,450"], {}, (FLAG, "ambiguous_number_format")),
    ("Accounting negative with evidence", ["(1,200.50)", "3,450.00"], {}, [-1200.5, 3450.0]),
    ("Unicode minus", ["−7", "3"], {}, [-7, 3]),
    ("Exponent", ["1e3", "2.5"], {}, [1000.0, 2.5]),
    ("Zeros and negatives kept", ["0", "-0.5", "12.25"], {}, [0.0, -0.5, 12.25]),
    ("Missing stays missing", ["5", "", "NA", "null", "7"], {}, [5, None, None, None, 7]),
    ("Leading zeros", ["00123", "04567"], {}, ("identifier",)),
    ("Beyond 64 bits", ["123456789012345678901234", "5"], {}, ("identifier",)),
    ("Too precise for a float", ["0.12345678901234567890", "1.5"], {}, (FLAG, "too_precise")),
    ("One currency", ["$5.25", "$1,000.00"], {}, [5.25, 1000.0]),
    ("Euro with decimal comma", ["€1.234,56", "€0,99"], {}, [1234.56, 0.99]),
    ("Mixed currencies", ["$100", "€200", "KSh 300"], {}, (FLAG, "mixed_units")),
    ("Unit on some values only", ["$5", "5"], {}, (FLAG, "mixed_units")),
    ("Percent and fraction mixed", ["10%", "0.5"], {}, (FLAG, "mixed_units")),
    ("Percentages", ["10%", "12.5%", "-3%"], {}, [10.0, 12.5, -3.0]),
    ("Units not interpreted", ["5 kg", "7 kg"], {}, (FLAG, "unrecognised_number_format")),
    ("Indian grouping not interpreted", ["1,23,456", "2,34,567"], {}, (FLAG, "unrecognised_number_format")),
    ("ISO dates", ["2024-02-29", "2024-12-31"], {}, ["2024-02-29", "2024-12-31"]),
    ("Day-first proven", ["31/12/2024", "01/02/2024"], {}, ["2024-12-31", "2024-02-01"]),
    ("Month-first proven", ["12/31/2024", "01/02/2024"], {}, ["2024-12-31", "2024-01-02"]),
    ("Ambiguous dates", ["01/02/2024", "03/04/2024"], {}, (FLAG, "ambiguous_dates")),
    ("Declared day-first", ["01/02/2024"], {"date_order": "day_first"}, ["2024-02-01"]),
    ("Contradictory dates", ["31/12/2024", "12/31/2024"], {}, (FLAG, "contradictory_dates")),
    ("Not a leap year", ["29/02/2023", "15/03/2023"], {}, (FLAG, "invalid_dates")),
    ("Leap year", ["29/02/2024", "15/03/2024"], {}, ["2024-02-29", "2024-03-15"]),
    ("Two-digit year", ["01/02/24", "13/02/24"], {}, (FLAG, "two_digit_year")),
    ("Mixed date styles", ["2024-01-05", "05/01/2024"], {}, (FLAG, "mixed_date_formats")),
]


@pytest.mark.parametrize(("description", "values", "options", "expected"), SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_no_silent_misinterpretation(description, values, options, expected) -> None:
    result = interpret_column(pd.Series(values, dtype=object), **options)
    if isinstance(expected, tuple) and expected[0] == FLAG:
        assert result.detected_type == "text", description
        assert result.issue == expected[1], (description, result.issue)
        assert result.restriction == "strict"
        assert result.reason
        assert result.values.tolist() == values  # kept exactly as uploaded
        return
    if expected == ("identifier",):
        assert result.detected_type == "text" and result.restriction == "identifier"
        assert result.values.tolist() == values
        return
    stored = [None if pd.isna(v) else v for v in result.values.tolist()]
    assert stored == expected, description
    if result.detected_type == "integer":
        assert all(isinstance(v, int) for v in stored if v is not None)


def test_interpretation_ignores_the_server_locale() -> None:
    values = pd.Series(["1,200", "3,450"], dtype=object)
    baseline = interpret_column(values)
    for name in ("de_DE.UTF-8", "fr_FR.UTF-8", "en_US.UTF-8", "C.UTF-8"):
        try:
            previous = locale.setlocale(locale.LC_ALL, name)
        except locale.Error:
            continue
        try:
            result = interpret_column(values)
            assert (result.issue, result.values.tolist()) == (baseline.issue, baseline.values.tolist())
        finally:
            locale.setlocale(locale.LC_ALL, previous)


# --------------------------------------------------------------------- end to end


def _upload(client: TestClient, content: bytes, **fields: str) -> int:
    response = client.post(
        "/datasets/upload", data={"name": "", **fields},
        files={"file": ("sales.csv", content, "text/csv")}, follow_redirects=False,
    )
    assert response.status_code == 303, response.text
    return int(response.headers["location"].rsplit("/", 1)[1])


def _ask(app: FastAPI, client: TestClient, dataset_id: int, query: str) -> AnalysisHistory:
    app.state.ai_provider = FakeProvider(sql_replies=[sql(query)] * 3)
    response = client.post(f"/datasets/{dataset_id}/analyze", data={"question": "q"}, follow_redirects=False)
    assert response.status_code in (200, 303)
    with app.state.databases.session_factory() as db:
        return db.query(AnalysisHistory).filter_by(dataset_id=dataset_id).order_by(AnalysisHistory.id.desc()).first()


REVENUE = b'region,revenue\nNorth,"1,200"\nSouth,"3,450"\nEast,"10,000"\n'


def test_original_revenue_regression_is_exactly_14650(app: FastAPI, auth_client: TestClient) -> None:
    dataset_id = _upload(auth_client, REVENUE, number_format="dot_decimal")
    entry = _ask(app, auth_client, dataset_id, "SELECT SUM(revenue) AS total_revenue FROM dataset")
    assert entry.status == "answered"
    assert entry.query_results["rows"] == [[14650]]
    assert isinstance(entry.query_results["rows"][0][0], int)


def test_without_declaration_the_wrong_answer_is_refused(app: FastAPI, auth_client: TestClient) -> None:
    dataset_id = _upload(auth_client, REVENUE)
    entry = _ask(app, auth_client, dataset_id, "SELECT SUM(revenue) AS total_revenue FROM dataset")
    assert entry.status == "failed"
    assert entry.query_results is None  # 14 is never shown
    assert "revenue" in entry.error_message


def test_numerical_sorting(app: FastAPI, auth_client: TestClient) -> None:
    content = b'item,price\na,"$9.00"\nb,"$1,000.00"\nc,"$80.50"\nd,"$100.00"\n'
    dataset_id = _upload(auth_client, content)
    entry = _ask(app, auth_client, dataset_id, "SELECT item, price FROM dataset ORDER BY price DESC")
    assert entry.status == "answered"
    assert [r[1] for r in entry.query_results["rows"]] == [1000.0, 100.0, 80.5, 9.0]


def test_original_data_is_preserved(app: FastAPI, auth_client: TestClient) -> None:
    content = b'item,price,note\na," $1,000.50 ",  keep  spacing \nb,$2.00,x\n'
    dataset_id = _upload(auth_client, content)
    with app.state.databases.session_factory() as db:
        dataset = db.get(Dataset, dataset_id)
        table = dataset.table_name
    with app.state.databases.datasets_engine.connect() as conn:
        rows = conn.execute(text(f'SELECT price, price_original, note FROM "{table}" ORDER BY rowid')).fetchall()
    assert [tuple(r) for r in rows] == [(1000.5, " $1,000.50 ", "  keep  spacing "), (2.0, "$2.00", "x")]


def test_financial_values_are_not_rounded_at_ingestion() -> None:
    values = ["1234567.89", "0.01", "19.99", "1000000.10"]
    result = interpret_column(pd.Series(values, dtype=object))
    for text_value, stored in zip(values, result.values.tolist()):
        assert Decimal(repr(stored)) == Decimal(text_value)
