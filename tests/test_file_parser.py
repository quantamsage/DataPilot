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
    assert [c.column_name for c in parsed.columns] == ["name", "score"]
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
