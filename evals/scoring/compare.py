"""Execution-based comparison of a query result with a gold answer (design §3.6).

The result of the executed SQL is compared with the gold answer, never the SQL
text, so any equivalent query counts. The rules, and why:

1. **Rows.** The result must have exactly the gold's number of rows, and must not
   be truncated. A missing or extra row changes the answer.
2. **Columns.** Column names and extra columns are ignored (a model may alias
   differently or add context), but every gold answer column must be matched by
   a distinct result column holding the same values.
3. **Order.** Row order counts only for questions that ask for an order (gold
   ``ordered``). Otherwise rows are matched as a multiset.
4. **Integers** (counts, integer sums) must match exactly; 7.0 equals 7.
5. **Other numbers** must match within a relative tolerance of 1e-9: SQLite
   computes in IEEE doubles, the gold in exact Decimal, and that is the only
   difference allowed.
6. **Rounding requested** (gold ``round``): the value must be rounded to that
   many places (|v - round(v, p)| <= 1e-9) and lie within half a unit of the
   last place of the exact gold (plus 1e-9). This accepts either tie-breaking
   rule but rejects an unrounded or wrongly rounded figure.
7. **Rounding not requested**: a model may still round voluntarily, to 2 or more
   decimal places; the value must then be within half a unit of its last
   decimal place. Rounding to fewer than 2 places when not asked is a different
   figure and counts as wrong.
8. **Percentages** are numbers like any other: 7.08 and 0.0708 differ, so a
   scaling error is wrong.
9. **Dates** match their ISO text ('2024-03-31', optionally with ' 00:00:00').
   **Months** match 'YYYY-MM' (also 'YYYY-MM-01', and the month number or English
   name when all gold months are in one year). **Quarters** match 'YYYY-Q1', 'Q1'
   or the quarter number when all are in one year. **Booleans** match 1/0,
   true/false.
10. **Text** matches exactly (case and spacing included): '00089' is not 89.
11. **NULL** matches only NULL.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from evals.gold import GoldAnswer, Month, Quarter

REL_TOLERANCE = Decimal("1e-9")
MIN_VOLUNTARY_PLACES = 2
_MONTH_NAMES = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTH_ABBR = {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}
_INT_TEXT = re.compile(r"^-?\d+$")
_NUMBER_TEXT = re.compile(r"^-?\d+(\.\d+)?$")
MAX_COLUMN_ASSIGNMENTS = 5000


@dataclass(frozen=True)
class Context:
    single_year: bool = True


@dataclass
class Comparison:
    match: bool
    reason: str
    evaluator_limit: bool = False


def _decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str) and _NUMBER_TEXT.match(value.strip()):
        try:
            return Decimal(value.strip())
        except InvalidOperation:
            return None
    return None


def _places(value: Decimal) -> int:
    exponent = value.normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def numbers_match(gold: Decimal | int, got: Any, round_places: int | None) -> bool:
    actual = _decimal(got)
    if actual is None or not actual.is_finite():
        return False
    if isinstance(gold, int) and not isinstance(gold, bool) and round_places is None:
        return actual == Decimal(gold)
    exact = Decimal(gold)
    if not exact.is_finite():
        return False
    tolerance = max(REL_TOLERANCE * abs(exact), Decimal("1e-12"))
    if round_places is not None:
        half = Decimal(5).scaleb(-(round_places + 1))
        rounded_ok = abs(actual - actual.quantize(Decimal(1).scaleb(-round_places))) <= Decimal("1e-9")
        return rounded_ok and abs(actual - exact) <= half + Decimal("1e-9")
    if abs(actual - exact) <= tolerance:
        return True
    places = _places(actual)
    if places >= MIN_VOLUNTARY_PLACES:
        return abs(actual - exact) <= Decimal(5).scaleb(-(places + 1)) + Decimal("1e-12")
    return False


def values_match(gold: Any, got: Any, round_places: int | None = None, ctx: Context = Context()) -> bool:
    if gold is None:
        return got is None
    if got is None:
        return False
    if isinstance(gold, bool):
        if isinstance(got, bool):
            return got == gold
        if isinstance(got, int):
            return got == int(gold)
        return isinstance(got, str) and got.strip().lower() == ("true" if gold else "false")
    if isinstance(gold, Month):
        return _month_match(gold, got, ctx)
    if isinstance(gold, Quarter):
        return _quarter_match(gold, got, ctx)
    if isinstance(gold, date):
        return isinstance(got, str) and got.strip() in (gold.isoformat(), f"{gold.isoformat()} 00:00:00")
    if isinstance(gold, int | Decimal):
        return numbers_match(gold, got, round_places)
    if isinstance(gold, str):
        return isinstance(got, str) and got == gold
    return gold == got


def _month_match(gold: Month, got: Any, ctx: Context) -> bool:
    if isinstance(got, str):
        text = got.strip()
        if text in (str(gold), f"{gold}-01"):
            return True
        if ctx.single_year:
            if _INT_TEXT.match(text):
                return int(text) == gold.month
            lowered = text.lower()
            return _MONTH_NAMES.get(lowered) == gold.month or _MONTH_ABBR.get(lowered) == gold.month
        return False
    if isinstance(got, int) and not isinstance(got, bool) and ctx.single_year:
        return got == gold.month
    return False


def _quarter_match(gold: Quarter, got: Any, ctx: Context) -> bool:
    if isinstance(got, str):
        text = got.strip().upper().replace(" ", "")
        if text in (str(gold).upper(), f"{gold.year}Q{gold.quarter}"):
            return True
        if ctx.single_year:
            return text in (f"Q{gold.quarter}", str(gold.quarter))
        return False
    if isinstance(got, int) and not isinstance(got, bool) and ctx.single_year:
        return got == gold.quarter
    return False


def _context(gold: GoldAnswer) -> Context:
    years = {v.year for row in gold.rows for v in row if isinstance(v, Month | Quarter)}
    return Context(single_year=len(years) <= 1)


def _column_candidates(gold: GoldAnswer, columns: list[str], rows: list[list[Any]], ctx: Context) -> list[list[int]]:
    candidates = []
    for j, name in enumerate(gold.columns):
        places = gold.round.get(name)
        gold_values = [row[j] for row in gold.rows]
        found = []
        for k in range(len(columns)):
            got_values = [row[k] for row in rows]
            if gold.ordered:
                ok = all(values_match(g, v, places, ctx) for g, v in zip(gold_values, got_values, strict=True))
            else:
                ok = _multiset_match([[g] for g in gold_values], [[v] for v in got_values], [places], ctx)
            if ok:
                found.append(k)
        candidates.append(found)
    return candidates


def _multiset_match(gold_rows: list[list[Any]], got_rows: list[list[Any]], places: list[int | None], ctx: Context) -> bool:
    """Is there a one-to-one pairing of rows where every value matches? (augmenting paths)"""
    if len(gold_rows) != len(got_rows):
        return False
    edges = [
        [k for k, got in enumerate(got_rows) if all(values_match(g, v, p, ctx) for g, v, p in zip(gold, got, places, strict=True))]
        for gold in gold_rows
    ]
    owner: dict[int, int] = {}

    def assign(i: int, seen: set[int]) -> bool:
        for k in edges[i]:
            if k in seen:
                continue
            seen.add(k)
            if k not in owner or assign(owner[k], seen):
                owner[k] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(gold_rows)))


def compare(gold: GoldAnswer, columns: list[str], rows: list[list[Any]], truncated: bool = False) -> Comparison:
    """Does the executed result answer the question the way the gold does?"""
    if truncated:
        return Comparison(False, "result was truncated by the row limit")
    if len(rows) != len(gold.rows):
        return Comparison(False, f"{len(rows)} rows, expected {len(gold.rows)}")
    if not gold.rows:
        return Comparison(True, "both empty")
    ctx = _context(gold)
    candidates = _column_candidates(gold, columns, rows, ctx)
    missing = [gold.columns[j] for j, c in enumerate(candidates) if not c]
    if missing:
        return Comparison(False, f"no result column matches {missing}")
    places = [gold.round.get(n) for n in gold.columns]
    tried = 0
    def assignments(prefix=()):
        if len(prefix) == len(candidates):
            yield prefix
            return
        for k in candidates[len(prefix)]:
            if k not in prefix:
                yield from assignments((*prefix, k))

    for assignment in assignments():
        tried += 1
        if tried > MAX_COLUMN_ASSIGNMENTS:
            return Comparison(False, "too many ambiguous column assignments (evaluator limit)", evaluator_limit=True)
        projected = [[row[k] for k in assignment] for row in rows]
        if gold.ordered:
            ok = all(
                all(values_match(g, v, p, ctx) for g, v, p in zip(grow, prow, places, strict=True))
                for grow, prow in zip(gold.rows, projected, strict=True)
            )
        else:
            ok = _multiset_match(gold.rows, projected, places, ctx)
        if ok:
            return Comparison(True, "match")
    return Comparison(False, "columns match individually but not row by row")
