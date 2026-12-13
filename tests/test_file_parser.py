import pandas as pd
import pytest

from app.services.file_parser import (
    DatasetParseError,
    detect_and_convert,
    parse_upload,
    sanitize_column_names,
)
from tests.helpers import SALES_CSV, SALES_XLSX_ROWS, make_xlsx


def _types(parsed) -> dict[str, str]:
    return {c.column_name: c.detected_type for c in parsed.columns}


# --------------------------------------------------------------------- CSV


def test_parse_csv_detects_columns_and_types() -> None:
    parsed = parse_upload("sales.csv", SALES_CSV)
    assert len(parsed.dataframe) == 5
    assert _types(parsed) == {
        "order_id": "integer",
        "product": "text",
        "region": "text",
        "units_sold": "integer",
        "unit_price": "float",
        "order_date": "datetime",
        "shipped": "boolean",
    }
    assert [c.original_name for c in parsed.columns][:2] == ["Order ID", "Product"]


def test_parse_csv_keeps_missing_values_as_null() -> None:
    frame = parse_upload("sales.csv", SALES_CSV).dataframe
    assert pd.isna(frame.loc[2, "units_sold"])
    assert pd.isna(frame.loc[3, "shipped"])


def test_parse_csv_semicolon_delimiter() -> None:
    parsed = parse_upload("data.csv", b"name;score\nann;1,5\nben;2\n")
    # "1,5" can only be a decimal comma (it is not valid thousands grouping), so the
    # column is converted and the uploaded text is kept beside it.
    assert [c.column_name for c in parsed.columns] == ["name", "score", "score_original"]
    assert parsed.dataframe["score"].tolist() == [1.5, 2.0]
    assert parsed.dataframe["score_original"].tolist() == ["1,5", "2"]
    assert len(parsed.dataframe) == 2


def test_parse_csv_with_bom_and_cp1252() -> None:
    bom = parse_upload("a.csv", "﻿city,pop\nNairobi,4\n".encode("utf-8"))
    assert bom.columns[0].column_name == "city"
    latin = parse_upload("b.csv", "café,n\ncrème,1\n".encode("cp1252"))
    assert latin.columns[0].original_name == "café"
    assert latin.dataframe.loc[0, "cafe"] == "crème"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"a,b\n", "no data rows"),
        (b"a,b\n,\n,\n", "no data rows"),
    ],
)
def test_parse_csv_rejects_empty_files(content: bytes, message: str) -> None:
    with pytest.raises(DatasetParseError, match=message):
        parse_upload("x.csv", content)


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(DatasetParseError, match="Unsupported file type"):
        parse_upload("notes.txt", b"a,b\n1,2\n")


# --------------------------------------------------------------------- Excel


def test_parse_excel() -> None:
    parsed = parse_upload("staff.xlsx", make_xlsx(SALES_XLSX_ROWS))
    assert len(parsed.dataframe) == 3
    assert _types(parsed) == {
        "employee": "text",
        "department": "text",
        "salary": "float",
        "start_date": "datetime",
        "remote": "boolean",
    }
    assert parsed.dataframe.loc[0, "start_date"] == "2021-03-01"
    assert parsed.dataframe.loc[1, "remote"] == 0


def test_parse_excel_rejects_invalid_file() -> None:
    with pytest.raises(DatasetParseError, match="valid .xlsx"):
        parse_upload("broken.xlsx", b"this is not a zip file")


# --------------------------------------------------------------------- columns & types


def test_sanitize_column_names() -> None:
    names = sanitize_column_names(["Total Sales ($)", "total sales", "", "2024 Revenue", "rowid", "Ünïcode", "a" * 80])
    assert names[0] == "total_sales"
    assert names[1] == "total_sales_2"
    assert names[2] == "column_3"
    assert names[3] == "c_2024_revenue"
    assert names[4] == "rowid_col"
    assert names[5] == "unicode"
    assert len(names[6]) == 60
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["1", "2", "-3"], "integer"),
        (["1.5", "2", "3e2"], "float"),
        (["TRUE", "false", ""], "boolean"),
        (["2024-01-01", "2024-12-31 10:30"], "datetime"),
        (["01/02/2024", "12/31/2024"], "datetime"),
        (["007", "123"], "text"),  # leading zeros: an identifier, not a number
        (["apple", "2"], "text"),
        (["", "NA", "null"], "text"),  # all missing
        (["99999999999999999999"], "text"),  # does not fit in 64-bit integer
        (["March", "April"], "text"),
    ],
)
def test_detect_types(values: list[str], expected: str) -> None:
    detected, _ = detect_and_convert(pd.Series(values))
    assert detected == expected


def test_missing_tokens_become_null() -> None:
    _, converted = detect_and_convert(pd.Series(["1", "NA", "n/a", "", "4"]))
    assert converted.isna().tolist() == [False, True, True, True, False]


def test_text_values_are_stored_unmodified() -> None:
    detected, converted = detect_and_convert(pd.Series(["  North", "South ", "", "NA"]))
    assert detected == "text"
    assert converted.tolist() == ["  North", "South ", None, None]


# --------------------------------------------------------------------- interpretation


def _column(parsed, name: str):
    return next(c for c in parsed.columns if c.column_name == name)


def test_ambiguous_thousands_are_kept_as_text_and_flagged() -> None:
    parsed = parse_upload("rev.csv", b"region,revenue\nA,\"1,200\"\nB,\"3,450\"\nC,\"10,000\"\n")
    revenue = _column(parsed, "revenue")
    assert revenue.detected_type == "text"
    assert revenue.interpretation["issue"] == "ambiguous_number_format"
    assert revenue.restriction == "strict"
    assert parsed.dataframe["revenue"].tolist() == ["1,200", "3,450", "10,000"]
    assert "revenue_original" not in parsed.dataframe  # the column itself is the original


def test_declared_number_format_converts_and_keeps_originals() -> None:
    content = b"region,revenue\nA,\"1,200\"\nB,\"3,450\"\nC,\"10,000\"\n"
    parsed = parse_upload("rev.csv", content, number_format="dot_decimal")
    revenue = _column(parsed, "revenue")
    assert revenue.detected_type == "integer"
    assert revenue.interpretation["status"] == "converted"
    assert revenue.interpretation["original_column"] == "revenue_original"
    assert sum(parsed.dataframe["revenue"].tolist()) == 14650
    assert parsed.dataframe["revenue_original"].tolist() == ["1,200", "3,450", "10,000"]
    companion = _column(parsed, "revenue_original")
    assert companion.interpretation == {"status": "original", "source_column": "revenue", "restriction": "strict"}
    assert [c.column_name for c in parsed.columns] == ["region", "revenue", "revenue_original"]


def test_units_are_recorded() -> None:
    parsed = parse_upload("p.csv", b"price,discount\n$1.50,10%\n$2.25,12.5%\n")
    assert _column(parsed, "price").unit == "$"
    assert _column(parsed, "discount").unit == "%"
    assert parsed.dataframe["discount"].tolist() == [10.0, 12.5]


def test_companion_name_does_not_collide() -> None:
    parsed = parse_upload("p.csv", b"price,price_original\n$1.50,x\n$2.25,y\n")
    names = [c.column_name for c in parsed.columns]
    assert names == ["price", "price_original_2", "price_original"]
    assert _column(parsed, "price").interpretation["original_column"] == "price_original_2"


def test_unknown_declarations_are_rejected() -> None:
    with pytest.raises(DatasetParseError, match="number format"):
        parse_upload("a.csv", b"a\n1\n", number_format="locale")
    with pytest.raises(DatasetParseError, match="date order"):
        parse_upload("a.csv", b"a\n1\n", date_order="guess")


def test_excel_native_numbers_are_not_reinterpreted() -> None:
    rows = [["code", "amount", "when"], ["A", 1234.5, None], ["B", 0.1, None]]
    from datetime import datetime as _dt

    rows[1][2] = _dt(2024, 2, 1)
    rows[2][2] = _dt(2024, 3, 1)
    parsed = parse_upload("n.xlsx", make_xlsx(rows))
    amount = _column(parsed, "amount")
    assert amount.detected_type == "float"
    assert parsed.dataframe["amount"].tolist() == [1234.5, 0.1]
    assert "amount_original" not in parsed.dataframe
    assert parsed.dataframe["when"].tolist() == ["2024-02-01", "2024-03-01"]


def test_excel_text_cells_follow_the_same_rules_as_csv() -> None:
    rows = [["amount"], ["1,200"], ["3,450"]]
    parsed = parse_upload("t.xlsx", make_xlsx(rows))
    assert _column(parsed, "amount").interpretation["issue"] == "ambiguous_number_format"


def test_ambiguous_dates_are_flagged_and_declared_order_resolves_them() -> None:
    content = b"when\n01/02/2025\n03/04/2025\n"
    flagged = _column(parse_upload("d.csv", content), "when")
    assert flagged.detected_type == "text"
    assert flagged.interpretation["issue"] == "ambiguous_dates"

    parsed = parse_upload("d.csv", content, date_order="day_first")
    assert parsed.dataframe["when"].tolist() == ["2025-02-01", "2025-04-03"]
    assert parsed.dataframe["when_original"].tolist() == ["01/02/2025", "03/04/2025"]
    assert "declared at upload" in _column(parsed, "when").interpretation["rule"]


def test_iso_dates_need_no_companion() -> None:
    parsed = parse_upload("sales.csv", SALES_CSV)
    assert "order_date_original" not in parsed.dataframe
    assert _column(parsed, "order_date").interpretation == {"status": "plain"}
