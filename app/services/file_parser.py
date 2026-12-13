"""Parse uploaded CSV / Excel files into a typed DataFrame.

Responsibilities:
* read the raw file (CSV with delimiter/encoding detection, or the first .xlsx sheet);
* turn arbitrary header text into safe, unique SQL column names;
* decide, conservatively, how every column should be read (integer, float,
  boolean, datetime or text) — see app/services/interpretation.py.

A column is converted only when every value reads one way; otherwise it stays
text and is flagged. When conversion changes how a value is written ("$1,200.50"
-> 1200.5), the uploaded text is kept in a companion "<column>_original" column.
Rows that are completely empty (common at the end of Excel sheets) are skipped.
"""

import csv
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import PurePath

import pandas as pd

from app.services.interpretation import (
    DATE_ORDERS,
    NUMBER_FORMATS,
    interpret_column,
)

SUPPORTED_EXTENSIONS = (".csv", ".xlsx")
MAX_COLUMNS = 500
MAX_COLUMN_NAME_LENGTH = 60
# Shape limits keep one upload from exhausting memory or making every page slow.
MAX_ROWS = 1_000_000
MAX_CELLS = 5_000_000
# Excel's own per-cell limit; longer values are almost always corrupt input.
MAX_CELL_CHARS = 32_767

# .xlsx files are ZIP archives. These limits reject "zip bombs" (tiny files that
# expand to gigabytes) before openpyxl unpacks anything.
MAX_XLSX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_XLSX_ENTRIES = 2_000
MAX_XLSX_COMPRESSION_RATIO = 200

_ZIP_MAGIC = b"PK\x03\x04"
_BINARY_SNIFF_BYTES = 64 * 1024
_MAX_PARSER_MESSAGE = 200

COLUMN_TYPES = ("integer", "float", "boolean", "datetime", "text")

# Names SQLite treats specially; a user column with one of these names would
# shadow the table's implicit rowid.
_RESERVED_COLUMN_NAMES = {"rowid", "oid", "_rowid_"}

_DATE_RE = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"  # date part, e.g. 2024-01-31 or 31/01/2024
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"  # optional time part
)
# Public alias: the data-quality checks use the same definition of "looks like a date".
DATE_PATTERN = _DATE_RE
ORIGINAL_SUFFIX = "_original"
# Longest column name the storage layer accepts (dataset_storage.COLUMN_NAME_RE).
_MAX_STORED_NAME = 64


class DatasetParseError(Exception):
    """The uploaded file could not be turned into a dataset. Message is user-facing."""


@dataclass(frozen=True)
class ParsedColumn:
    column_name: str
    original_name: str
    detected_type: str
    unit: str | None = None
    # How the column was read (app/services/interpretation.py); None for columns
    # created before Phase 2. "original" marks a companion column of uploaded text.
    interpretation: dict[str, object] | None = field(default=None, compare=False)

    @property
    def restriction(self) -> str | None:
        value = (self.interpretation or {}).get("restriction")
        return value if isinstance(value, str) else None


@dataclass(frozen=True)
class ParsedDataset:
    dataframe: pd.DataFrame  # columns already renamed to ParsedColumn.column_name
    columns: list[ParsedColumn]


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def parse_upload(
    filename: str,
    content: bytes,
    *,
    number_format: str = "auto",
    date_order: str = "auto",
) -> ParsedDataset:
    """Parse an upload. ``number_format`` / ``date_order`` are the user's optional declarations."""
    if number_format not in NUMBER_FORMATS:
        raise DatasetParseError("Unknown number format.")
    if date_order not in DATE_ORDERS:
        raise DatasetParseError("Unknown date order.")
    extension = file_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DatasetParseError("Unsupported file type. Please upload a .csv or .xlsx file.")
    if not content:
        raise DatasetParseError("The uploaded file is empty.")

    native: list[str | None] | None = None
    if extension == ".csv":
        _check_csv_content(content)
        raw = _read_csv(content)
    else:
        _check_xlsx_archive(content)
        raw, native = _read_excel(content)
    return _build_dataset(raw, native=native, number_format=number_format, date_order=date_order)


# --------------------------------------------------------------------------- content checks


def _check_csv_content(content: bytes) -> None:
    """The extension says CSV; make sure the bytes are text, not some other format."""
    head = content[:_BINARY_SNIFF_BYTES]
    if head.startswith(_ZIP_MAGIC):
        raise DatasetParseError("This file is a ZIP/Excel archive, not a CSV file. Upload Excel files with the .xlsx extension.")
    if b"\x00" in head:
        raise DatasetParseError("This file appears to be binary, not a CSV text file.")


def _check_xlsx_archive(content: bytes) -> None:
    """Validate the .xlsx ZIP container before openpyxl expands it."""
    if not content.startswith(_ZIP_MAGIC):
        raise DatasetParseError("This file is not a valid .xlsx workbook.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise DatasetParseError("This file is not a valid .xlsx workbook.") from exc

    if len(entries) > MAX_XLSX_ENTRIES:
        raise DatasetParseError("The workbook contains too many internal parts to be processed safely.")
    total = sum(e.file_size for e in entries)
    if total > MAX_XLSX_UNCOMPRESSED_BYTES:
        raise DatasetParseError(
            f"The workbook expands to more than {MAX_XLSX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB and cannot be processed."
        )
    for entry in entries:
        if entry.compress_size and entry.file_size / entry.compress_size > MAX_XLSX_COMPRESSION_RATIO and entry.file_size > 1024 * 1024:
            raise DatasetParseError("The workbook is compressed suspiciously well and cannot be processed safely.")
    if not any(e.filename == "xl/workbook.xml" for e in entries):
        raise DatasetParseError("This file is not a valid .xlsx workbook.")


# --------------------------------------------------------------------------- reading


def _decode(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")  # never fails


def _detect_delimiter(text: str) -> str:
    sample = text[:64 * 1024]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_csv(content: bytes) -> pd.DataFrame:
    text = _decode(content)
    try:
        return pd.read_csv(
            io.StringIO(text),
            sep=_detect_delimiter(text),
            dtype=str,
            keep_default_na=False,  # we decide what counts as missing ourselves
            skip_blank_lines=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetParseError("The file does not contain any data.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        detail = str(exc).strip().splitlines()[0][:_MAX_PARSER_MESSAGE] if str(exc).strip() else "invalid format"
        raise DatasetParseError(f"The CSV file could not be parsed: {detail}") from exc


def _read_excel(content: bytes) -> tuple[pd.DataFrame, list[str | None]]:
    """Read the first sheet as text, plus which columns Excel itself typed.

    A column whose every non-empty cell is an Excel number (or date) is "native":
    its text is canonical, so it is not re-interpreted for regional formats.
    """
    try:
        frame = pd.read_excel(io.BytesIO(content), sheet_name=0, engine="openpyxl", dtype=object)
    except Exception as exc:  # openpyxl raises many different error types for bad files
        raise DatasetParseError("The Excel file could not be read. Make sure it is a valid .xlsx file.") from exc
    native = [_native_kind(frame.iloc[:, i]) for i in range(frame.shape[1])]
    return frame.apply(lambda col: col.map(_excel_value_to_text)), native


def _native_kind(column: pd.Series) -> str | None:
    kinds: set[str] = set()
    for value in column:
        if value is None or value is pd.NaT or (isinstance(value, float) and pd.isna(value)):
            continue
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            kinds.add("number")
        elif isinstance(value, (datetime, date)):
            kinds.add("datetime")
        else:
            return None
    return kinds.pop() if len(kinds) == 1 else None


def _check_cell_lengths(raw: pd.DataFrame) -> None:
    for position, name in enumerate(raw.columns):
        lengths = raw.iloc[:, position].astype(str).str.len()
        if len(lengths) and lengths.max() > MAX_CELL_CHARS:
            raise DatasetParseError(
                f"A value in column “{str(name)[:60]}” is longer than {MAX_CELL_CHARS:,} characters, "
                "which usually means the file is malformed."
            )


def _excel_value_to_text(value: object) -> str:
    """Normalise Excel cell values to text so CSV and Excel share one type-detection path."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return repr(value)  # shortest text that reads back as exactly this float
    return str(value)


# --------------------------------------------------------------------------- columns


def sanitize_column_names(names: list[object]) -> list[str]:
    """Convert header labels into lowercase snake_case identifiers that are unique."""
    result: list[str] = []
    used: set[str] = set()
    for index, raw in enumerate(names, start=1):
        text = unicodedata.normalize("NFKD", str(raw)).encode("ascii", "ignore").decode("ascii")
        name = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
        if not name:
            name = f"column_{index}"
        if name[0].isdigit():
            name = f"c_{name}"
        if name in _RESERVED_COLUMN_NAMES:
            name = f"{name}_col"
        name = name[:MAX_COLUMN_NAME_LENGTH]

        candidate, suffix = name, 2
        while candidate in used:
            tail = f"_{suffix}"
            candidate = name[: MAX_COLUMN_NAME_LENGTH - len(tail)] + tail
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


# --------------------------------------------------------------------------- types


def detect_and_convert(values: pd.Series) -> tuple[str, pd.Series]:
    """Detect the column type from its text values and return converted values.

    Kept for callers that only need the type; see interpretation.interpret_column
    for units, originals and the reasons a column was left as text.
    """
    result = interpret_column(values)
    return result.detected_type, result.values


# --------------------------------------------------------------------------- assembly


def _build_dataset(
    raw: pd.DataFrame,
    *,
    native: list[str | None] | None = None,
    number_format: str = "auto",
    date_order: str = "auto",
) -> ParsedDataset:
    if raw.shape[1] == 0:
        raise DatasetParseError("The file does not contain any columns.")
    if raw.shape[1] > MAX_COLUMNS:
        raise DatasetParseError(f"The file has {raw.shape[1]} columns; the maximum is {MAX_COLUMNS}.")
    if raw.shape[0] > MAX_ROWS:
        raise DatasetParseError(f"The file has {raw.shape[0]:,} rows; the maximum is {MAX_ROWS:,}.")
    if raw.shape[0] * raw.shape[1] > MAX_CELLS:
        raise DatasetParseError(
            f"The file has {raw.shape[0] * raw.shape[1]:,} cells (rows × columns); the maximum is {MAX_CELLS:,}."
        )
    _check_cell_lengths(raw)

    original_names = [str(c) for c in raw.columns]
    column_names = sanitize_column_names(original_names)
    used = set(column_names)

    converted: dict[str, pd.Series] = {}
    columns: list[ParsedColumn] = []
    for position, (original, name) in enumerate(zip(original_names, column_names)):
        result = interpret_column(
            raw.iloc[:, position],
            number_format=number_format,
            date_order=date_order,
            native=native[position] if native else None,
        )
        metadata = result.metadata()
        companion = None
        if result.originals is not None:
            companion = _companion_name(name, used)
            metadata["original_column"] = companion
        converted[name] = result.values
        columns.append(
            ParsedColumn(
                column_name=name,
                original_name=original,
                detected_type=result.detected_type,
                unit=result.unit,
                interpretation=metadata,
            )
        )
        if companion is not None:
            converted[companion] = result.originals
            columns.append(
                ParsedColumn(
                    column_name=companion,
                    original_name=f"{original} (as uploaded)",
                    detected_type="text",
                    interpretation={"status": "original", "source_column": name, "restriction": "strict"},
                )
            )

    frame = pd.DataFrame(converted)
    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise DatasetParseError("The file has a header row but no data rows.")
    return ParsedDataset(dataframe=frame, columns=columns)


def _companion_name(name: str, used: set[str]) -> str:
    """A unique, storable name for the column that keeps the uploaded text of ``name``."""
    base = name[: _MAX_STORED_NAME - len(ORIGINAL_SUFFIX)] + ORIGINAL_SUFFIX
    candidate, suffix = base, 2
    while candidate in used:
        tail = f"_{suffix}"
        candidate = base[: _MAX_STORED_NAME - len(tail)] + tail
        suffix += 1
    used.add(candidate)
    return candidate


def is_companion(column: ParsedColumn) -> bool:
    return (column.interpretation or {}).get("status") == "original"
