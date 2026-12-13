"""Canonical records -> the CSV/XLSX bytes DataPilot must ingest (design §3.3, step 2).

The rendered file is only what gets uploaded. Gold answers never read it.

Field render options:

* ``int``: ``grouping`` ("," -> ``1,200``), ``zero_pad`` (width);
* ``decimal``: ``style`` ("plain" keeps the Decimal as written, "us" -> ``1,234.56``,
  "eu" -> ``1.234,56``), ``places``, ``prefix`` (e.g. "$"), ``prefix_field`` (a text
  field holding the prefix per record), ``suffix`` (e.g. "%");
* ``date``: ``date`` ("iso" default, "dmy" -> ``31/12/2024``, "mdy" -> ``12/31/2024``);
* any field: ``omit`` (not written to the file; used for helper fields).
"""

import csv
import io
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from openpyxl import Workbook

from evals.datasets import Dataset, Field


def _decimal(value: Decimal, options: dict[str, Any], record: dict[str, Any]) -> str:
    style = options.get("style", "plain")
    places = options.get("places")
    if style == "plain":
        text = format(value, "f") if places is None else f"{value:.{places}f}"
    elif style == "us":
        text = f"{value:,.{places if places is not None else 2}f}"
    elif style == "eu":
        us = f"{value:,.{places if places is not None else 2}f}"
        text = us.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    else:
        raise ValueError(f"unknown decimal style {style!r}")
    prefix = options.get("prefix") or (record[options["prefix_field"]] if "prefix_field" in options else "")
    return f"{prefix}{text}{options.get('suffix', '')}"


def _int(value: int, options: dict[str, Any]) -> str:
    if "zero_pad" in options:
        return f"{value:0{options['zero_pad']}d}"
    if options.get("grouping") == ",":
        return f"{value:,}"
    return str(value)


def _date(value: date, options: dict[str, Any]) -> str:
    style = options.get("date", "iso")
    if style == "iso":
        return value.isoformat()
    if style == "dmy":
        return value.strftime("%d/%m/%Y")
    if style == "mdy":
        return value.strftime("%m/%d/%Y")
    raise ValueError(f"unknown date style {style!r}")


def cell_text(f: Field, value: Any, record: dict[str, Any]) -> str:
    if value is None:
        return ""
    if f.kind == "bool":
        return "true" if value else "false"
    if f.kind == "int":
        return _int(value, f.render)
    if f.kind == "decimal":
        return _decimal(value, f.render, record)
    if f.kind == "date":
        return _date(value, f.render)
    return str(value)


def _written(dataset: Dataset) -> list[Field]:
    return [f for f in dataset.fields if not f.render.get("omit")]


def render_csv(dataset: Dataset) -> bytes:
    fields = _written(dataset)
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=dataset.csv_options.get("delimiter", ","), lineterminator="\n")
    writer.writerow([f.header for f in fields])
    for record in dataset.records:
        writer.writerow([cell_text(f, record[f.name], record) for f in fields])
    return buffer.getvalue().encode("utf-8")


def render_xlsx(dataset: Dataset) -> bytes:
    """Native Excel cells: numbers as numbers, dates as dates, booleans as booleans."""
    fields = _written(dataset)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append([f.header for f in fields])
    for record in dataset.records:
        row: list[Any] = []
        for f in fields:
            value = record[f.name]
            if value is None:
                row.append(None)
            elif f.kind == "decimal":
                row.append(float(value))
            elif f.kind == "date":
                row.append(datetime(value.year, value.month, value.day))
            else:
                row.append(value)
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def render(dataset: Dataset) -> bytes:
    """The bytes to upload for ``dataset``."""
    if dataset.source_file is not None:
        return dataset.source_file.read_bytes()
    if dataset.filename.endswith(".xlsx"):
        return render_xlsx(dataset)
    if dataset.filename.endswith(".csv"):
        return render_csv(dataset)
    raise ValueError(f"cannot render {dataset.filename!r}")
