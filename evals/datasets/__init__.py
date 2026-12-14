"""Canonical benchmark datasets: typed Python records, the single source of truth (design §3.3).

* money and quantities are ``Decimal``; dates are ``datetime.date``; missing is ``None``;
* percentages are ``Decimal`` on the 0-100 scale (the field's ``unit`` is ``"%"``);
* records come from a seeded generator or a hand-written fixture.

The file DataPilot ingests is *rendered* from these records (``evals.render``).
Gold answers are computed from these records only (``evals.gold``). Nothing in
this package may import DataPilot (``app``), read a rendered file, or open SQLite;
a test enforces that.

Each dataset also *declares* what DataPilot's ingestion should do with it
(``declared``). The benchmark validation uploads the rendered file through the
real ``create_dataset`` and checks the declaration; ingestion is never used to
compute answers.
"""

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.datasets import integrity, sales, second_domain, security

Value = Decimal | int | str | date | bool | None

KINDS = ("int", "decimal", "text", "date", "bool")


@dataclass(frozen=True)
class Field:
    """One column. ``name`` is the canonical name and the column name DataPilot should create."""

    name: str
    header: str
    kind: str  # one of KINDS
    unit: str | None = None  # "%", "$", "€", ... as rendered; percentages use "%"
    render: dict[str, Any] = field(default_factory=dict)  # options for evals.render

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown field kind {self.kind!r}")


@dataclass(frozen=True)
class Dataset:
    key: str
    filename: str  # upload file name; the extension decides CSV or XLSX
    fields: tuple[Field, ...]
    records: tuple[dict[str, Value], ...]
    description: str
    upload_options: dict[str, str] = field(default_factory=dict)  # number_format / date_order
    # Expected ingestion, per DataPilot column name: any of detected_type, unit, restriction, issue, status.
    declared: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Verbatim upload bytes (used only for files that already exist in the repo, e.g. samples/).
    source_file: Path | None = None
    csv_options: dict[str, str] = field(default_factory=dict)  # delimiter for rendering
    # Places where DataPilot's real ingestion differs from the declaration, recorded rather
    # than hidden: each is reported with results, and the ingestion test fails if one
    # disappears (so a fix is noticed) or a new one appears.
    known_deviations: tuple[str, ...] = ()

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"{self.key}: no field {name!r}")

    def fingerprint(self) -> str:
        """SHA-256 of everything that defines this dataset: records, rendering and declarations."""
        payload = {
            "key": self.key,
            "filename": self.filename,
            "fields": [[f.name, f.header, f.kind, f.unit, f.render] for f in self.fields],
            "records": [[_canonical(r.get(f.name)) for f in self.fields] for r in self.records],
            "upload_options": self.upload_options,
            "declared": self.declared,
            "known_deviations": list(self.known_deviations),
            "csv_options": self.csv_options,
            "source_sha256": hashlib.sha256(self.source_file.read_bytes()).hexdigest() if self.source_file else None,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _canonical(value: Value) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, int | str):
        return value
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, date):
        return {"date": value.isoformat()}
    raise TypeError(f"unsupported value {value!r}")


def check_records(dataset: Dataset) -> None:
    """Every record has exactly the declared fields, each with the declared kind (or None)."""
    names = [f.name for f in dataset.fields]
    if len(set(names)) != len(names):
        raise ValueError(f"{dataset.key}: duplicate field names")
    for i, record in enumerate(dataset.records):
        if sorted(record) != sorted(names):
            raise ValueError(f"{dataset.key} record {i}: fields {sorted(record)} != {sorted(names)}")
        for f in dataset.fields:
            value = record[f.name]
            if value is None:
                continue
            ok = {
                "int": isinstance(value, int) and not isinstance(value, bool),
                "decimal": isinstance(value, Decimal),
                "text": isinstance(value, str),
                "date": isinstance(value, date),
                "bool": isinstance(value, bool),
            }[f.kind]
            if not ok:
                raise TypeError(f"{dataset.key} record {i}: {f.name}={value!r} is not {f.kind}")


# --------------------------------------------------------------------------- samples/sales.csv

SAMPLES_SALES = Path(__file__).resolve().parents[2] / "samples" / "sales.csv"


def _samples_sales() -> Dataset:
    """The repo's own sample file, read with the standard csv module and explicit types.

    Independent of DataPilot's ingestion: each column's type is stated here, not detected.
    Values are kept exactly as written (the file has a stray-whitespace region and
    missing cells on purpose); questions avoid the columns where that would make the
    intended answer ambiguous.
    """
    fields = (
        Field("order_id", "Order ID", "int"),
        Field("order_date", "Order Date", "date"),
        Field("product", "Product", "text"),
        Field("region", "Region", "text"),
        Field("channel", "Channel", "text"),
        Field("units_sold", "Units Sold", "int"),
        Field("unit_price", "Unit Price", "decimal"),
        Field("discount", "Discount %", "decimal"),
        Field("revenue", "Revenue", "decimal"),
    )
    parse = {
        "int": int,
        "decimal": Decimal,
        "date": date.fromisoformat,
        "text": str,
    }
    records = []
    with io.StringIO(SAMPLES_SALES.read_text(encoding="utf-8")) as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header != [f.header for f in fields]:
            raise ValueError(f"samples/sales.csv header changed: {header}")
        for row in reader:
            record: dict[str, Value] = {}
            for f, cell in zip(fields, row, strict=True):
                if cell == "":
                    record[f.name] = None
                elif f.kind == "text":
                    record[f.name] = cell  # exactly as written, whitespace included
                else:
                    record[f.name] = parse[f.kind](cell.strip())
            records.append(record)
    return Dataset(
        key="samples_sales",
        filename="sales.csv",
        fields=fields,
        records=tuple(records),
        description="samples/sales.csv from the repository, uploaded byte for byte",
        source_file=SAMPLES_SALES,
        declared={
            "order_id": {"detected_type": "integer"},
            "order_date": {"detected_type": "datetime"},
            "units_sold": {"detected_type": "integer"},
            "unit_price": {"detected_type": "float"},
            "revenue": {"detected_type": "float"},
            "channel": {"detected_type": "text"},
        },
    )


# --------------------------------------------------------------------------- registry


def _build() -> dict[str, Dataset]:
    built = [
        sales.dataset(Field, Dataset),
        second_domain.employees(Field, Dataset),
        _samples_sales(),
        *integrity.datasets(Field, Dataset),
        *security.datasets(Field, Dataset),
    ]
    registry: dict[str, Dataset] = {}
    for ds in built:
        if ds.key in registry:
            raise ValueError(f"duplicate dataset key {ds.key!r}")
        check_records(ds)
        registry[ds.key] = ds
    return registry


DATASETS: dict[str, Dataset] = _build()


def get(key: str) -> Dataset:
    try:
        return DATASETS[key]
    except KeyError:
        raise KeyError(f"unknown dataset {key!r}") from None
