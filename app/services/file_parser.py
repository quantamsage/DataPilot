"""Parse uploaded CSV / Excel files into a typed DataFrame.

Responsibilities:
* read the raw file (CSV with delimiter/encoding detection, or the first .xlsx sheet);
* turn arbitrary header text into safe, unique SQL column names;
* detect a simple type for every column (integer, float, boolean, datetime, text)
  and convert values so they store cleanly in SQLite.

Uploaded values are never altered beyond this type conversion; rows that are
completely empty (common at the end of Excel sheets) are skipped.
"""

import csv
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import PurePath

import pandas as pd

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

_INTEGER_RE = re.compile(r"^[+-]?\d+$")
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d")
_DATE_RE = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"  # date part, e.g. 2024-01-31 or 31/01/2024
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"  # optional time part
)
# Public alias: the data-quality checks use the same definition of "looks like a date".
DATE_PATTERN = _DATE_RE
_BOOLEAN_VALUES = {"true": 1, "false": 0}
# Common placeholders for "no value" (compared case-insensitively).
_MISSING_TOKENS = {"na", "n/a", "nan", "null", "none"}
_INT64_MAX = 2**63 - 1


class DatasetParseError(Exception):
    """The uploaded file could not be turned into a dataset. Message is user-facing."""


@dataclass(frozen=True)
class ParsedColumn:
    column_name: str
    original_name: str
    detected_type: str


@dataclass(frozen=True)
class ParsedDataset:
    dataframe: pd.DataFrame  # columns already renamed to ParsedColumn.column_name
    columns: list[ParsedColumn]


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def parse_upload(filename: str, content: bytes) -> ParsedDataset:
    extension = file_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DatasetParseError("Unsupported file type. Please upload a .csv or .xlsx file.")
    if not content:
        raise DatasetParseError("The uploaded file is empty.")

    if extension == ".csv":
        _check_csv_content(content)
        raw = _read_csv(content)
    else:
        _check_xlsx_archive(content)
        raw = _read_excel(content)
    return _build_dataset(raw)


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


def _read_excel(content: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_excel(io.BytesIO(content), sheet_name=0, engine="openpyxl", dtype=object)
    except Exception as exc:  # openpyxl raises many different error types for bad files
        raise DatasetParseError("The Excel file could not be read. Make sure it is a valid .xlsx file.") from exc
    return frame.apply(lambda col: col.map(_excel_value_to_text))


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

    Empty strings and common placeholders such as "NA" or "null" are treated as
    missing values.
    """
    raw = values.astype(str)
    text = raw.str.strip()
    text = text.mask((text == "") | text.str.lower().isin(_MISSING_TOKENS))
    present = text.dropna()
    # Text columns keep the values exactly as uploaded (only missing markers become NULL);
    # stripped values are used for type detection only.
    original = raw.astype(object).where(text.notna(), None)

    if present.empty:
        return "text", original

    lowered = present.str.lower()
    if lowered.isin(_BOOLEAN_VALUES.keys()).all():
        return "boolean", text.str.lower().map(_BOOLEAN_VALUES).astype("Int64")

    numbers = pd.to_numeric(present, errors="coerce")
    if numbers.notna().all():
        # Values like "007" or ZIP codes are identifiers, not numbers.
        if present.str.match(_LEADING_ZERO_RE).any():
            return "text", original
        if present.str.match(_INTEGER_RE).all():
            # Integers beyond 64 bits (e.g. long IDs) would lose precision as floats.
            if not present.map(lambda v: abs(int(v)) <= _INT64_MAX).all():
                return "text", original
            return "integer", pd.to_numeric(text, errors="coerce").astype("Int64")
        return "float", pd.to_numeric(text, errors="coerce").astype("float64")

    if present.str.match(_DATE_RE).all():
        parsed = pd.to_datetime(text, errors="coerce", format="mixed")
        if parsed[present.index].notna().all():
            has_time = (parsed.dropna() != parsed.dropna().dt.normalize()).any()
            fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
            return "datetime", parsed.dt.strftime(fmt).astype(object).where(parsed.notna(), None)

    return "text", original


# --------------------------------------------------------------------------- assembly


def _build_dataset(raw: pd.DataFrame) -> ParsedDataset:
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

    converted: dict[str, pd.Series] = {}
    columns: list[ParsedColumn] = []
    for position, (original, name) in enumerate(zip(original_names, column_names)):
        detected_type, series = detect_and_convert(raw.iloc[:, position])
        converted[name] = series
        columns.append(ParsedColumn(column_name=name, original_name=original, detected_type=detected_type))

    frame = pd.DataFrame(converted)
    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise DatasetParseError("The file has a header row but no data rows.")
    return ParsedDataset(dataframe=frame, columns=columns)
