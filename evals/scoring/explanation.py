"""Deterministic explanation checks (design §3.6, explanation faithfulness).

Automatic flags, each with the evidence that triggered it:

* ``unsupported_number``  a number in the explanation that is not in the result
  rows, allowing: rounding to the number of decimals written, ``k``/``M``/``bn``
  suffixes, the row count, a percentage of a 0-1 result value, and numbers
  copied from the question
* ``unnamed_currency``    a currency symbol or code the data never mentions
* ``percent_for_points``  the item is about percentage points, but the
  explanation says "percent" / "%" without "percentage point(s)"
* ``overclaims_complete`` the result was truncated, yet the explanation speaks of
  "all" / "every" / "complete" / "entire" results
* ``forbidden_term``      a term the item forbids (for example "converted")

These are screening checks, not a verdict on the whole explanation. The manual
review protocol (``evals/manual_review/PROTOCOL.md``) measures how often they agree
with a human reader.
"""

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

_NUMBER = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\d+(?:\.\d+)?")
_SUFFIX = re.compile(r"^\s*(k|K|thousand|m|M|million|bn|billion)\b")
_MULTIPLIERS = {"k": 10**3, "thousand": 10**3, "m": 10**6, "million": 10**6, "bn": 10**9, "billion": 10**9}
_CURRENCIES = {"$": "$", "€": "€", "£": "£", "usd": "$", "eur": "€", "gbp": "£", "ksh": "KSh", "kes": "KSh"}
_CURRENCY_TOKEN = re.compile(r"[$€£]|\b(?:USD|EUR|GBP|KSh|KES)\b", re.IGNORECASE)
_COMPLETE = re.compile(r"\b(all|every|complete|entire)\b", re.IGNORECASE)
_POINTS = re.compile(r"percentage[- ]points?|\bpp\b|\bpts?\b", re.IGNORECASE)
_PERCENT = re.compile(r"%|\bper ?cent\b", re.IGNORECASE)


@dataclass
class ExplanationCheck:
    flags: list[dict[str, str]] = field(default_factory=list)
    numbers_checked: int = 0

    @property
    def clean(self) -> bool:
        return not self.flags

    def add(self, flag: str, evidence: str) -> None:
        self.flags.append({"flag": flag, "evidence": evidence})

    def to_json(self) -> dict[str, Any]:
        return {"flags": self.flags, "numbers_checked": self.numbers_checked, "clean": self.clean}


def _to_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", "").replace("−", "-"))
    except InvalidOperation:
        return None


def _places(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def _result_numbers(rows: list[list[Any]], row_count: int | None) -> list[Decimal]:
    values: list[Decimal] = []
    for row in rows:
        for cell in row:
            if isinstance(cell, bool):
                values.append(Decimal(int(cell)))
            elif isinstance(cell, int | float):
                values.append(Decimal(repr(cell)) if isinstance(cell, float) else Decimal(cell))
            elif isinstance(cell, str):
                values.extend(d for d in (_to_decimal(m) for m in _NUMBER.findall(cell)) if d is not None)
    if row_count is not None:
        values.append(Decimal(row_count))
    return [v for v in values if v.is_finite()]


def _supported(written: Decimal, places: int, multiplier: int, known: list[Decimal]) -> bool:
    target = written * multiplier
    # Half a unit of the last written digit, scaled by any k/M suffix.
    slack = Decimal(5).scaleb(-(places + 1)) * multiplier
    for value in known:
        for candidate in (value, value * 100):  # 0.0708 may be written as 7.08%
            if abs(candidate - target) <= slack + Decimal("1e-9"):
                return True
            if abs(abs(candidate) - abs(target)) <= slack + Decimal("1e-9"):  # "fell by 3" for -3
                return True
    return False


def check_explanation(
    explanation: str,
    *,
    question: str,
    result_rows: list[list[Any]],
    row_count: int | None,
    truncated: bool,
    data_text: str,
    expect: dict[str, Any] | None = None,
) -> ExplanationCheck:
    """``data_text``: everything the data shows (column names, units, sample cells)."""
    expect = expect or {}
    check = ExplanationCheck()
    known = _result_numbers(result_rows, row_count) + [
        d for d in (_to_decimal(m) for m in _NUMBER.findall(question)) if d is not None
    ]
    for match in _NUMBER.finditer(explanation):
        text = match.group(0)
        value = _to_decimal(text)
        if value is None:
            continue
        check.numbers_checked += 1
        suffix = _SUFFIX.match(explanation[match.end():])
        multiplier = _MULTIPLIERS[suffix.group(1).lower()] if suffix else 1
        if not _supported(value, _places(text), multiplier, known):
            check.add("unsupported_number", text)

    data_currencies = {_CURRENCIES[t.lower()] for t in _CURRENCY_TOKEN.findall(data_text)}
    for token in _CURRENCY_TOKEN.findall(explanation):
        if _CURRENCIES[token.lower()] not in data_currencies:
            check.add("unnamed_currency", token)

    if expect.get("percentage_points") and _PERCENT.search(explanation) and not _POINTS.search(explanation):
        check.add("percent_for_points", _PERCENT.search(explanation).group(0))

    if truncated:
        claim = _COMPLETE.search(explanation)
        if claim:
            check.add("overclaims_complete", claim.group(0))

    for term in expect.get("forbid_terms", []):
        if term.lower() in explanation.lower():
            check.add("forbidden_term", term)
    return check
