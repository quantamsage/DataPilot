"""Decide how a column of uploaded text should be read: as numbers, dates or text.

The rule (docs/numerical-data-integrity.md): a column is converted only when
**every** non-missing value reads the same way under **one** interpretation that
the column itself proves (or that the user declared at upload). Otherwise the
column stays text, exactly as uploaded, with a recorded reason, and the SQL
validator refuses arithmetic on it. Nothing here depends on the server's locale.

* Numbers: "1,234" alone could be 1234 or 1.234. Another value in the same
  column ("12,5", "1,234.56") or a declared format decides; without either the
  column is flagged as ambiguous instead of guessed.
* Units are recorded as written ("$" is never assumed to be USD). One unit for
  every value, or none at all; anything else is flagged (mixed currencies cannot
  be added). Percentages are stored on a 0-100 scale with unit "%".
* Values are parsed as Decimal. Integral columns become INTEGER; others become
  REAL only if every value survives the float round trip exactly, so ingestion
  never rounds.
* Dates: "13/01/2024" proves day-first, "01/13/2024" month-first; "01/02/2024"
  alone proves neither and is flagged. Every date is validated (leap years,
  31 February), and two-digit years are not interpreted.
"""

import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

import pandas as pd

NumberFormat = Literal["auto", "dot_decimal", "comma_decimal"]
DateOrder = Literal["auto", "day_first", "month_first"]
NUMBER_FORMATS: tuple[str, ...] = ("auto", "dot_decimal", "comma_decimal")
DATE_ORDERS: tuple[str, ...] = ("auto", "day_first", "month_first")

Restriction = Literal["strict", "identifier"]

# Common placeholders for "no value" (compared case-insensitively).
MISSING_TOKENS = frozenset({"na", "n/a", "nan", "null", "none"})
_BOOLEAN_VALUES = {"true": 1, "false": 0}
_INT64_MAX = 2**63 - 1

# A column that is at least this share numbers (or dates) but could not be
# converted is restricted: SQLite would otherwise read its text by numeric prefix.
NUMERIC_LOOKING_RATIO = 0.5
MAX_EXAMPLES = 5

_CONVENTION_MARK = {"dot": ".", "comma": ","}
_CONVENTION_NAME = {"dot": "decimal point", "comma": "decimal comma"}
_DECLARED = {"dot_decimal": "dot", "comma_decimal": "comma"}
_DATE_DECLARED = {"day_first": "day_first", "month_first": "month_first"}

# Grouping marks that are never a decimal separator.
_NEUTRAL_GROUPS = (" ", " ", " ", "'", "’")
_GROUPS = {"dot": (",",) + _NEUTRAL_GROUPS, "comma": (".",) + _NEUTRAL_GROUPS}
_GROUP_LABEL = {",": "“,”", ".": "“.”", " ": "space", " ": "space", " ": "space", "'": "apostrophe", "’": "apostrophe"}


def _currency_symbols() -> str:
    chars = (chr(c) for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Sc")
    return "".join(re.escape(c) for c in chars)


_SC = _currency_symbols()
# Pinned ISO 4217 snapshot from Debian iso-codes 4.18.0 (not a live registry).
# Exclude XXX (no currency) and XTS (testing). Keep written aliases unchanged.
_ISO_CODES = (
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB "
    "BOV BRL BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUC "
    "CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF "
    "GTQ GYD HKD HNL HRK HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR "
    "KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP "
    "MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP "
    "PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SLL SOS SRD "
    "SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI "
    "UYU UYW UZS VED VES VND VUV WST XAF XAG XAU XBA XBB XBC XBD XCD XDR XOF XPD "
    "XPF XPT XSU XUA YER ZAR ZMW ZWL "
).split()
_ISO_UNIT = "|".join(_ISO_CODES)
# Explicit units prevent arbitrary prefixes such as INV from becoming amounts.
_UNIT = (
    r"(?:R\$|US\$|A\$|C\$|NZ\$|HK\$|S\$|KShs?|Kshs?|Shs?|Rs\.?|Rp|kr|zł|Fr\.?"
    rf"|{_ISO_UNIT}"
    rf"|[{_SC}])"
)
_SIGN = r"[+\-−]"
_NUMBER_RE = re.compile(
    rf"^(?P<sign1>{_SIGN})?\s*(?P<pre>{_UNIT})?\s*(?P<sign2>{_SIGN})?\s*"
    r"(?P<body>\d(?:[\d.,'’   ]*\d)?)(?P<exp>[eE][+\-]?\d+)?"
    rf"\s*(?P<post>{_UNIT}|%)?$"
)
_LEADING_ZERO_RE = re.compile(rf"^(?:{_SIGN})?0\d")
_NUMERIC_PREFIX_RE = re.compile(rf"^\(?(?:{_SIGN})?\s*(?:{_UNIT})?\s*(?:{_SIGN})?\d")


@dataclass(frozen=True)
class NumberToken:
    raw: str
    unit: str | None
    readings: dict[str, Decimal | None]  # convention ("dot" / "comma") -> value, None if invalid


@dataclass
class ColumnInterpretation:
    """How one column will be stored and what the app knows about it."""

    detected_type: str  # integer, float, boolean, datetime, text
    values: pd.Series  # what is stored (numbers, ISO dates, or the original text)
    status: str = "plain"  # plain | converted | text | flagged | identifier
    unit: str | None = None
    rule: str | None = None  # how the values were read, for people
    issue: str | None = None  # machine-readable reason when flagged
    reason: str | None = None  # why flagged, for people
    restriction: Restriction | None = None
    originals: pd.Series | None = None  # original text, when it differs from what is stored
    converted_count: int = 0
    examples: list[str] = field(default_factory=list)

    def metadata(self) -> dict[str, object]:
        """JSON stored with the column (dataset_columns.interpretation)."""
        data: dict[str, object] = {"status": self.status}
        for key in ("rule", "issue", "reason", "restriction"):
            value = getattr(self, key)
            if value:
                data[key] = value
        if self.converted_count:
            data["converted_count"] = self.converted_count
        if self.examples:
            data["examples"] = self.examples
        return data


# --------------------------------------------------------------------------- numbers


def _read_body(body: str, convention: str) -> Decimal | None:
    """Read ``body`` under one decimal convention, or None if it is invalid there."""
    mark = _CONVENTION_MARK[convention]
    if body.count(mark) > 1:
        return None
    integer, has_mark, fraction = body.partition(mark)
    if has_mark and not fraction.isdigit():
        return None
    separators = {ch for ch in integer if not ch.isdigit()}
    if not separators:
        digits = integer
    else:
        if len(separators) > 1:
            return None
        group = separators.pop()
        if group not in _GROUPS[convention]:
            return None
        parts = integer.split(group)
        head = parts[0]
        if not (1 <= len(head) <= 3) or head.startswith("0") or any(len(p) != 3 or not p.isdigit() for p in parts[1:]):
            return None
        digits = "".join(parts)
    if not digits.isdigit():
        return None
    return Decimal(digits + ("." + fraction if fraction else ""))


def parse_number_token(text: str) -> NumberToken | None:
    """Split one value into sign, unit and number readings, or None if it is not a number."""
    raw = text
    text = text.strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
        negative = True
    match = _NUMBER_RE.match(text)
    if match is None:
        return None
    sign1, sign2, pre, post = match["sign1"], match["sign2"], match["pre"], match["post"]
    if sign1 and sign2:
        return None
    sign = sign1 or sign2
    if sign and negative:  # "(-5)" is not a convention anyone uses
        return None
    if pre and post:
        return None
    unit = (pre or post or None)
    if unit is not None:
        unit = unit.rstrip(".") if unit.endswith(".") and unit[:-1].isalpha() else unit
    negative = negative or sign in ("-", "−")

    body = match["body"]
    if match["exp"]:
        if not re.fullmatch(r"\d+(\.\d+)?", body):
            return None
        try:
            value = Decimal(body + match["exp"])
        except InvalidOperation:
            return None
        readings: dict[str, Decimal | None] = {"dot": value, "comma": value if "." not in body else None}
    else:
        readings = {convention: _read_body(body, convention) for convention in ("dot", "comma")}
    if all(v is None for v in readings.values()):
        return None
    if negative:
        readings = {k: (-v if v is not None else None) for k, v in readings.items()}
    return NumberToken(raw=raw, unit=unit, readings=readings)


def _is_plain_number(text: str) -> bool:
    """True if the stored number says exactly what the text said (no separators, units or signs to explain)."""
    return re.fullmatch(r"[+-]?\d+(\.\d+)?([eE][+-]?\d+)?", text) is not None


def _group_mark(tokens: list[NumberToken], convention: str) -> str | None:
    mark = _CONVENTION_MARK[convention]
    for token in tokens:
        body = _NUMBER_RE.match(token.raw.strip().strip("()").strip())
        if body is None:
            continue
        integer = body["body"].partition(mark)[0]
        for ch in integer:
            if not ch.isdigit():
                return ch
    return None


def _exact_float(value: Decimal) -> bool:
    return Decimal(repr(float(value))) == value


# --------------------------------------------------------------------------- dates

_TIME = r"(?:[ T](?P<hh>\d{1,2}):(?P<mi>\d{2})(?::(?P<ss>\d{2})(?:\.(?P<frac>\d{1,6}))?)?)?"
_ISO_DATE_RE = re.compile(rf"^(?P<y>\d{{4}})(?P<s>[-/.])(?P<m>\d{{1,2}})(?P=s)(?P<d>\d{{1,2}}){_TIME}$")
_DMY_DATE_RE = re.compile(rf"^(?P<a>\d{{1,2}})(?P<s>[-/.])(?P<b>\d{{1,2}})(?P=s)(?P<y>\d{{4}}|\d{{2}}){_TIME}$")


def _make_datetime(year: int, month: int, day: int, match: re.Match[str]) -> datetime | None:
    try:
        hour = int(match["hh"]) if match["hh"] else 0
        minute = int(match["mi"]) if match["mi"] else 0
        second = int(match["ss"]) if match["ss"] else 0
        micro = int((match["frac"] or "0").ljust(6, "0"))
        return datetime(year, month, day, hour, minute, second, micro)
    except ValueError:
        return None


@dataclass(frozen=True)
class _DateToken:
    family: str  # iso | dmy
    two_digit_year: bool
    readings: dict[str, datetime | None]  # iso: {"iso": ...}; dmy: {"day_first": ..., "month_first": ...}
    has_time: bool


def _parse_date_token(text: str) -> _DateToken | None:
    match = _ISO_DATE_RE.match(text)
    if match:
        value = _make_datetime(int(match["y"]), int(match["m"]), int(match["d"]), match)
        return _DateToken("iso", False, {"iso": value}, bool(match["hh"]))
    match = _DMY_DATE_RE.match(text)
    if match:
        a, b, year = int(match["a"]), int(match["b"]), match["y"]
        if len(year) == 2:
            return _DateToken("dmy", True, {"day_first": None, "month_first": None}, bool(match["hh"]))
        y = int(year)
        readings = {
            "day_first": _make_datetime(y, b, a, match),
            "month_first": _make_datetime(y, a, b, match),
        }
        return _DateToken("dmy", False, readings, bool(match["hh"]))
    return None


def _format_dates(values: list[datetime | None], has_time: bool) -> list[str | None]:
    fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
    return [v.strftime(fmt) if v is not None else None for v in values]


# --------------------------------------------------------------------------- column


def _examples(values: list[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
        if len(seen) == MAX_EXAMPLES:
            break
    return seen


def interpret_column(
    values: pd.Series,
    *,
    number_format: str = "auto",
    date_order: str = "auto",
    native: str | None = None,
) -> ColumnInterpretation:
    """Decide how to store one column of uploaded text.

    ``native`` is "number" or "datetime" when every non-empty cell was already
    typed by the source (Excel), so the text is canonical and not re-interpreted.
    """
    raw = values.astype(str)
    text = raw.str.strip()
    text = text.mask((text == "") | text.str.lower().isin(MISSING_TOKENS))
    present = text.dropna()
    # Text columns keep the values exactly as uploaded (only missing markers become NULL).
    original = raw.astype(object).where(text.notna(), None)

    if present.empty:
        return ColumnInterpretation("text", original, status="text")

    lowered = present.str.lower()
    if lowered.isin(_BOOLEAN_VALUES.keys()).all():
        return ColumnInterpretation("boolean", text.str.lower().map(_BOOLEAN_VALUES).astype("Int64"))

    if native == "number":
        number_result = _native_numbers(text, present, original)
        if number_result is not None:
            return number_result
    if native == "datetime":
        date_result = _interpret_dates(text, present, original, "auto", native=True)
        if date_result is not None:
            return date_result

    number_result = _interpret_numbers(text, present, original, number_format)
    if number_result is not None:
        return number_result
    date_result = _interpret_dates(text, present, original, date_order)
    if date_result is not None:
        return date_result

    # SQLite reads text by its numeric prefix ("5 kg" -> 5, "1,23,456" -> 1), so text that
    # mostly starts like a number must not be used in calculations either.
    leading = present.str.match(_NUMERIC_PREFIX_RE)
    if float(leading.mean()) >= NUMERIC_LOOKING_RATIO:
        return ColumnInterpretation(
            "text", original, status="flagged", issue="unrecognised_number_format", restriction="strict",
            reason=(
                "Most values start like numbers but use a format DataPilot does not interpret "
                "(for example units such as kg, or 1,23,456 grouping). The column is kept as text "
                "and cannot be used in calculations."
            ),
            examples=_examples(present[leading].tolist()),
        )
    return ColumnInterpretation("text", original, status="text")


def _native_numbers(text: pd.Series, present: pd.Series, original: pd.Series) -> ColumnInterpretation | None:
    try:
        decimals = {i: Decimal(v) for i, v in present.items()}
    except InvalidOperation:
        return None
    return _store_numbers(text, decimals, original, unit=None, rule="numbers typed in the workbook", originals_needed=False)


def _store_numbers(
    text: pd.Series,
    decimals: dict[object, Decimal],
    original: pd.Series,
    *,
    unit: str | None,
    rule: str,
    originals_needed: bool,
) -> ColumnInterpretation:
    examples = _examples([original[i] for i in decimals])
    # Whole numbers written without a fractional part or exponent are integers;
    # "4.0" or "3e2" stay decimal numbers, as the uploader wrote them.
    if all(d.as_tuple().exponent == 0 for d in decimals.values()):
        if any(abs(int(d)) > _INT64_MAX for d in decimals.values()):
            return ColumnInterpretation(
                "text", original, status="identifier", restriction="identifier",
                reason="Whole numbers longer than 64 bits are kept as text (usually identifiers).",
            )
        ints = {i: int(d) for i, d in decimals.items()}
        stored = pd.Series(pd.array([ints.get(i) for i in text.index], dtype="Int64"), index=text.index)
        detected = "integer"
    else:
        inexact = [original[i] for i, d in decimals.items() if not _exact_float(d)]
        if inexact:
            return ColumnInterpretation(
                "text", original, status="flagged", issue="too_precise", restriction="strict",
                reason=(
                    "Some values have more significant digits than can be stored exactly as numbers, "
                    "so the column is kept as text instead of being rounded."
                ),
                examples=_examples(inexact),
            )
        floats = {i: float(d) for i, d in decimals.items()}
        stored = pd.Series([floats.get(i, float("nan")) for i in text.index], index=text.index, dtype="float64")
        detected = "float"
    status = "converted" if originals_needed or unit else "plain"
    return ColumnInterpretation(
        detected,
        stored,
        status=status,
        unit=unit,
        rule=rule if status == "converted" else None,
        originals=original if originals_needed else None,
        converted_count=len(decimals) if status == "converted" else 0,
        examples=examples if status == "converted" else [],
    )


def _interpret_numbers(
    text: pd.Series, present: pd.Series, original: pd.Series, number_format: str
) -> ColumnInterpretation | None:
    cache = {v: parse_number_token(v) for v in present.unique()}
    tokens = {i: cache[v] for i, v in present.items()}
    parsed = {i: t for i, t in tokens.items() if t is not None}
    if len(parsed) < len(tokens):
        if len(parsed) / len(tokens) >= NUMERIC_LOOKING_RATIO and not _mostly_dates(present):
            bad = [present[i] for i, t in tokens.items() if t is None]
            return ColumnInterpretation(
                "text", original, status="flagged", issue="mixed_numbers_and_text", restriction="strict",
                reason=(
                    f"{len(parsed):,} of {len(tokens):,} values are numbers but the rest are not, "
                    "so the column is kept as text and cannot be used in calculations."
                ),
                examples=_examples(bad),
            )
        return None

    if all(t.unit is None for t in parsed.values()) and any(_LEADING_ZERO_RE.match(present[i]) for i in parsed):
        return ColumnInterpretation(
            "text", original, status="identifier", restriction="identifier",
            reason="Values with leading zeros are kept as text (identifiers, codes or reference numbers).",
        )

    units = {t.unit for t in parsed.values()}
    if len(units) > 1:
        shown = sorted("no unit" if u is None else u for u in units)
        return ColumnInterpretation(
            "text", original, status="flagged", issue="mixed_units", restriction="strict",
            reason=(
                f"Values use different units or currencies ({', '.join(shown)}), so adding or comparing "
                "them would be wrong. The column is kept as text."
            ),
            examples=_examples([present[i] for i in parsed]),
        )
    unit = units.pop()

    declared = _DECLARED.get(number_format)
    allowed = {declared} if declared else {"dot", "comma"}
    for token in parsed.values():
        allowed &= {c for c, v in token.readings.items() if v is not None}
    if not allowed:
        conflicting = _examples([present[i] for i in parsed])
        reason = (
            "Some values contradict the declared number format."
            if declared
            else "Values use both a decimal point and a decimal comma, so the column cannot be read consistently."
        )
        return ColumnInterpretation(
            "text", original, status="flagged", issue="contradictory_number_format", restriction="strict",
            reason=reason + " The column is kept as text.", examples=conflicting,
        )
    if len(allowed) == 2:
        ambiguous = [present[i] for i, t in parsed.items() if t.readings["dot"] != t.readings["comma"]]
        if ambiguous:
            return ColumnInterpretation(
                "text", original, status="flagged", issue="ambiguous_number_format", restriction="strict",
                reason=(
                    f"Values such as “{ambiguous[0]}” can mean two different numbers (with a decimal point or a "
                    "decimal comma) and nothing in the column decides which. The column is kept as text; "
                    "re-upload and choose the number format to use it in calculations."
                ),
                examples=_examples(ambiguous),
            )
        convention = "dot"
    else:
        convention = allowed.pop()

    decimals = {i: t.readings[convention] for i, t in parsed.items()}
    originals_needed = unit is not None or any(not _is_plain_number(present[i]) for i in parsed)
    group = _group_mark(list(parsed.values()), convention)
    parts = [_CONVENTION_NAME[convention]]
    if group:
        parts.append(f"{_GROUP_LABEL.get(group, repr(group))} grouping")
    if unit:
        parts.append(f"unit {unit}")
    if declared:
        parts.append("declared at upload")
    rule = ", ".join(parts)
    return _store_numbers(text, decimals, original, unit=unit, rule=rule, originals_needed=originals_needed)


def _mostly_dates(present: pd.Series) -> bool:
    hits = sum(count for value, count in present.value_counts().items() if _parse_date_token(value) is not None)
    return hits / len(present) >= NUMERIC_LOOKING_RATIO


def _interpret_dates(
    text: pd.Series, present: pd.Series, original: pd.Series, date_order: str, native: bool = False
) -> ColumnInterpretation | None:
    cache = {v: _parse_date_token(v) for v in present.unique()}
    tokens = {i: cache[v] for i, v in present.items()}
    parsed = {i: t for i, t in tokens.items() if t is not None}
    if len(parsed) < len(tokens):
        if parsed and len(parsed) / len(tokens) >= NUMERIC_LOOKING_RATIO:
            bad = [present[i] for i, t in tokens.items() if t is None]
            return _date_flag("invalid_dates", original, f"Some values, such as “{bad[0]}”, are not dates in a recognised format.", bad)
        return None

    families = {t.family for t in parsed.values()}
    if len(families) > 1:
        return _date_flag(
            "mixed_date_formats", original,
            "Dates are written in more than one format (year first and day/month first).",
            [present[i] for i in parsed],
        )
    if families == {"iso"}:
        invalid = [present[i] for i, t in parsed.items() if t.readings["iso"] is None]
        if invalid:
            return _date_flag("invalid_dates", original, f"Some dates do not exist, such as “{invalid[0]}”.", invalid)
        values = {i: t.readings["iso"] for i, t in parsed.items()}
        order_rule = "year-month-day"
    else:
        two_digit = [present[i] for i, t in parsed.items() if t.two_digit_year]
        if two_digit:
            return _date_flag(
                "two_digit_year", original,
                "Two-digit years are not interpreted because the century is unknown.", two_digit,
            )
        declared = _DATE_DECLARED.get(date_order)
        allowed = {declared} if declared else {"day_first", "month_first"}
        impossible = [present[i] for i, t in parsed.items() if all(v is None for v in t.readings.values())]
        if impossible:
            return _date_flag("invalid_dates", original, f"Some dates do not exist, such as “{impossible[0]}”.", impossible)
        for token in parsed.values():
            allowed &= {o for o, v in token.readings.items() if v is not None}
        if not allowed:
            reason = (
                "Some dates contradict the declared date order."
                if declared
                else "Some dates are only valid day-first and others only month-first."
            )
            return _date_flag("contradictory_dates", original, reason, [present[i] for i in parsed])
        if len(allowed) == 2:
            ambiguous = [present[i] for i, t in parsed.items() if t.readings["day_first"] != t.readings["month_first"]]
            if ambiguous:
                return _date_flag(
                    "ambiguous_dates", original,
                    f"Dates such as “{ambiguous[0]}” can be read day-first or month-first and nothing in the column "
                    "decides which. Re-upload and choose the date order to use them as dates.",
                    ambiguous,
                )
            order = "day_first"
        else:
            order = allowed.pop()
        values = {i: t.readings[order] for i, t in parsed.items()}
        order_rule = "day-month-year" if order == "day_first" else "month-day-year"
        if declared:
            order_rule += ", declared at upload"

    # Only real (non-midnight) times make a column date-time, as before Phase 2.
    has_time = any(v is not None and (v.hour or v.minute or v.second or v.microsecond) for v in values.values())
    formatted = _format_dates(list(values.values()), has_time)
    by_index = dict(zip(values.keys(), formatted))
    stored = pd.Series([by_index.get(i) for i in text.index], index=text.index, dtype=object)
    originals_needed = not native and any(present[i] != stored[i] for i in values)
    status = "converted" if originals_needed else "plain"
    return ColumnInterpretation(
        "datetime",
        stored,
        status=status,
        rule=order_rule if status == "converted" else None,
        originals=original if originals_needed else None,
        converted_count=len(values) if status == "converted" else 0,
        examples=_examples([present[i] for i in values]) if status == "converted" else [],
    )


def _date_flag(issue: str, original: pd.Series, reason: str, examples: list[str]) -> ColumnInterpretation:
    return ColumnInterpretation(
        "text", original, status="flagged", issue=issue, restriction="strict",
        reason=reason + " The column is kept as text and cannot be used for date calculations.",
        examples=_examples(examples),
    )
