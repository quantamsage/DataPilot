"""Gold answers computed from canonical records only, with exact Decimal arithmetic (design §3.3).

Each answerable item carries a small declarative specification of its correct
answer. This module evaluates it with the standard library. ``evals.gold.crosscheck``
evaluates the same specification a second, independent way (pandas, floats);
the two must agree. A hand-written reference SQL query, run through the real
DataPilot pipeline, must then score correct against this gold: a third,
independent route to the same answer.

Specification (JSON)::

    {
      "where":    [cond, ...],               # AND; evaluated per record
      "group_by": [expr, ...],               # optional
      "select":   [column, ...],             # output columns, in order
      "having":   [cond, ...],               # on output columns, after grouping
      "order_by": [[name, "asc"|"desc"], ...],
      "limit":    n,
      "distinct": true,                      # row mode only
      "ordered":  true,                      # scoring: row order matters
      "round":    {name: places}             # the question asks for this rounding
    }
    column = {"as": name, "expr": expr, "hidden": bool}
           | {"as": name, "agg": fn, "expr": expr?, "where": [cond, ...]?, "hidden": bool}
    fn     = count | count_distinct | sum | avg | min | max     (SQL NULL semantics)
    expr   = "field" | {"lit": value} | {"col": name}
           | {"op": "+"|"-"|"*"|"/", "args": [expr, expr]}
           | {"fn": "month"|"quarter"|"year", "arg": expr}
           | {"fn": "pct", "args": [numerator, denominator]}         # numerator * 100 / denominator
           | {"window": "avg", "expr": expr, "partition_by": [expr]}  # over ALL records
    cond   = [expr, op, value]   op: = != < <= > >= between in not_in is_null not_null

With any aggregate (or a group_by) the query is in aggregate mode: one output row
per group, or exactly one row without group_by (even when no record matches).
Otherwise it is in row mode: one output row per matching record.

Hidden columns are computed (for ordering or post-expressions) but are not part
of the answer. ``tie_problems`` reports orderings that are not unique, so an
item never depends on how ties happen to be broken.
"""

import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext
from functools import total_ordering
from typing import Any

from evals import datasets

PRECISION = 50
AGGREGATES = ("count", "count_distinct", "sum", "avg", "min", "max")
OPERATORS = ("=", "!=", "<", "<=", ">", ">=", "between", "in", "not_in", "is_null", "not_null")
SPEC_KEYS = {"where", "group_by", "select", "having", "order_by", "limit", "distinct", "ordered", "round"}


class GoldSpecError(ValueError):
    """A gold specification is malformed or refers to unknown fields (an evaluator failure)."""


@total_ordering
@dataclass(frozen=True)
class Month:
    year: int
    month: int

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    def __lt__(self, other: "Month") -> bool:
        return (self.year, self.month) < (other.year, other.month)

    @classmethod
    def parse(cls, text: str) -> "Month":
        year, month = text.split("-")
        return cls(int(year), int(month))


@total_ordering
@dataclass(frozen=True)
class Quarter:
    year: int
    quarter: int

    def __str__(self) -> str:
        return f"{self.year:04d}-Q{self.quarter}"

    def __lt__(self, other: "Quarter") -> bool:
        return (self.year, self.quarter) < (other.year, other.quarter)


@dataclass
class GoldAnswer:
    columns: list[str]
    rows: list[list[Any]]
    ordered: bool = False
    round: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"columns": self.columns, "rows": [[_json_value(v) for v in row] for row in self.rows],
                "ordered": self.ordered, "round": self.round}


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, date):
        return {"date": value.isoformat()}
    if isinstance(value, Month):
        return {"month": str(value)}
    if isinstance(value, Quarter):
        return {"quarter": str(value)}
    return value


# --------------------------------------------------------------------------- expressions


def _num(value: Any) -> Decimal:
    if isinstance(value, bool):
        return Decimal(int(value))
    if isinstance(value, int | Decimal):
        return Decimal(value)
    raise GoldSpecError(f"not a number: {value!r}")


def _literal(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            return Decimal(value)
        except ArithmeticError:
            return value
    raise GoldSpecError(f"unsupported literal {value!r}")


class _Context:
    def __init__(self, record: dict[str, Any] | None, out: dict[str, Any] | None, engine: "_Engine") -> None:
        self.record = record
        self.out = out
        self.engine = engine


def _eval(expr: Any, ctx: _Context) -> Any:
    if isinstance(expr, str):
        if ctx.record is None:
            raise GoldSpecError(f"field {expr!r} used outside a record context")
        if expr not in ctx.record:
            raise GoldSpecError(f"unknown field {expr!r}")
        return ctx.record[expr]
    if not isinstance(expr, dict) or len(expr) == 0:
        raise GoldSpecError(f"bad expression {expr!r}")
    if "lit" in expr:
        return _literal(expr["lit"])
    if "col" in expr:
        if ctx.out is None or expr["col"] not in ctx.out:
            raise GoldSpecError(f"unknown output column {expr['col']!r}")
        return ctx.out[expr["col"]]
    if "op" in expr:
        a, b = (_eval(arg, ctx) for arg in expr["args"])
        if a is None or b is None:
            return None
        with localcontext() as c:
            c.prec = PRECISION
            x, y = _num(a), _num(b)
            if expr["op"] == "+":
                return x + y
            if expr["op"] == "-":
                return x - y
            if expr["op"] == "*":
                return x * y
            if expr["op"] == "/":
                return None if y == 0 else x / y  # SQLite: division by zero is NULL
        raise GoldSpecError(f"unknown operator {expr['op']!r}")
    if "fn" in expr:
        name = expr["fn"]
        if name == "pct":
            a, b = (_eval(arg, ctx) for arg in expr["args"])
            if a is None or b is None or _num(b) == 0:
                return None
            with localcontext() as c:
                c.prec = PRECISION
                return _num(a) * 100 / _num(b)
        value = _eval(expr["arg"], ctx)
        if value is None:
            return None
        if not isinstance(value, date):
            raise GoldSpecError(f"{name}() needs a date, got {value!r}")
        if name == "month":
            return Month(value.year, value.month)
        if name == "quarter":
            return Quarter(value.year, (value.month - 1) // 3 + 1)
        if name == "year":
            return value.year
        raise GoldSpecError(f"unknown function {name!r}")
    if "window" in expr:
        return ctx.engine.window(expr, ctx.record)
    raise GoldSpecError(f"bad expression {expr!r}")


def _coerce(value: Any, like: Any) -> Any:
    """Convert a JSON literal to the type of the value it is compared with."""
    if isinstance(value, dict):
        raise TypeError("expressions are evaluated before coercion")
    if isinstance(like, bool):
        if not isinstance(value, bool):
            raise GoldSpecError(f"compare a boolean with true/false, not {value!r}")
        return value
    if isinstance(like, Month):
        return Month.parse(value)
    if isinstance(like, date):
        return date.fromisoformat(value)
    if isinstance(like, int | Decimal):
        return _num(_literal(value))
    return value


def _compare(left: Any, op: str, right: Any) -> bool:
    if isinstance(left, int | Decimal) and not isinstance(left, bool):
        left = _num(left)
    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    raise GoldSpecError(f"unknown comparison {op!r}")


def _condition(cond: list[Any], ctx: _Context) -> bool:
    if not isinstance(cond, list) or len(cond) not in (2, 3):
        raise GoldSpecError(f"bad condition {cond!r}")
    left = _eval(cond[0], ctx)
    op = cond[1]
    if op not in OPERATORS:
        raise GoldSpecError(f"unknown operator {op!r}")
    if op == "is_null":
        return left is None
    if op == "not_null":
        return left is not None
    if left is None:
        return False  # SQL: comparisons with NULL are not true
    raw = cond[2]
    if op == "between":
        low, high = (_coerce(v, left) for v in raw)
        return _compare(left, ">=", low) and _compare(left, "<=", high)
    if op in ("in", "not_in"):
        found = any(_compare(left, "=", _coerce(v, left)) for v in raw)
        return found if op == "in" else not found
    right = _eval(raw, ctx) if isinstance(raw, dict) else _coerce(raw, left)
    if right is None:
        return False
    if isinstance(right, int | Decimal) and not isinstance(right, bool):
        right = _num(right)
    return _compare(left, op, right)


# --------------------------------------------------------------------------- aggregation


def _aggregate(fn: str, values: list[Any], count_rows: int) -> Any:
    if fn == "count":
        return count_rows if values is None else sum(1 for v in values if v is not None)
    present = [v for v in values if v is not None]
    if fn == "count_distinct":
        return len(set(present))
    if not present:
        return None
    if fn == "min":
        return min(present)
    if fn == "max":
        return max(present)
    with localcontext() as c:
        c.prec = PRECISION
        if fn == "sum":
            if all(isinstance(v, int) and not isinstance(v, bool) for v in present):
                return sum(present)
            return sum((_num(v) for v in present), Decimal(0))
        if fn == "avg":
            return sum((_num(v) for v in present), Decimal(0)) / len(present)
    raise GoldSpecError(f"unknown aggregate {fn!r}")


class _Engine:
    def __init__(self, records: tuple[dict[str, Any], ...]) -> None:
        self.records = records
        self._windows: dict[str, dict[tuple[Any, ...], Any]] = {}

    def window(self, expr: dict[str, Any], record: dict[str, Any] | None) -> Any:
        if record is None:
            raise GoldSpecError("window used outside a record context")
        if expr["window"] not in ("avg", "sum", "min", "max", "count"):
            raise GoldSpecError(f"unknown window function {expr['window']!r}")
        key = json.dumps(expr, sort_keys=True)
        if key not in self._windows:
            partitions: dict[tuple[Any, ...], list[Any]] = {}
            for r in self.records:  # over ALL records, before any filter
                part = tuple(_eval(p, _Context(r, None, self)) for p in expr.get("partition_by", []))
                partitions.setdefault(part, []).append(_eval(expr["expr"], _Context(r, None, self)))
            self._windows[key] = {p: _aggregate(expr["window"], v, len(v)) for p, v in partitions.items()}
        part = tuple(_eval(p, _Context(record, None, self)) for p in expr.get("partition_by", []))
        return self._windows[key][part]


# --------------------------------------------------------------------------- spec checks


def check_spec(spec: dict[str, Any]) -> None:
    """Reject malformed specifications before evaluating anything."""
    if not isinstance(spec, dict):
        raise GoldSpecError("gold must be an object")
    unknown = set(spec) - SPEC_KEYS
    if unknown:
        raise GoldSpecError(f"unknown gold keys {sorted(unknown)}")
    select = spec.get("select")
    if not isinstance(select, list) or not select:
        raise GoldSpecError("gold needs a non-empty select")
    names = [c.get("as") for c in select]
    if len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise GoldSpecError(f"select names must be unique non-empty strings: {names}")
    for column in select:
        extra = set(column) - {"as", "expr", "agg", "where", "hidden"}
        if extra:
            raise GoldSpecError(f"unknown column keys {sorted(extra)}")
        if "agg" in column:
            if column["agg"] not in AGGREGATES:
                raise GoldSpecError(f"unknown aggregate {column['agg']!r}")
            if column["agg"] != "count" and "expr" not in column:
                raise GoldSpecError(f"{column['as']}: {column['agg']} needs an expr")
        elif "expr" not in column:
            raise GoldSpecError(f"{column['as']}: needs expr or agg")
    visible = [c["as"] for c in select if not c.get("hidden")]
    if not visible:
        raise GoldSpecError("at least one answer column must be visible")
    for name, direction in spec.get("order_by", []):
        if name not in names or direction not in ("asc", "desc"):
            raise GoldSpecError(f"bad order_by entry {[name, direction]}")
    for name in spec.get("round", {}):
        if name not in visible:
            raise GoldSpecError(f"round refers to {name!r}, which is not a visible column")
    if "limit" in spec and (not isinstance(spec["limit"], int) or spec["limit"] < 1):
        raise GoldSpecError("limit must be a positive integer")
    if spec.get("ordered") and not spec.get("order_by"):
        raise GoldSpecError("an ordered answer needs order_by")
    if "distinct" in spec and _is_aggregate(spec):
        raise GoldSpecError("distinct is only for row mode")


def _is_aggregate(spec: dict[str, Any]) -> bool:
    return bool(spec.get("group_by")) or any("agg" in c for c in spec["select"])


# --------------------------------------------------------------------------- evaluation


@dataclass
class _Result:
    names: list[str]
    rows: list[dict[str, Any]]  # every column, hidden included, sorted but not limited


def _evaluate_all(spec: dict[str, Any], records: tuple[dict[str, Any], ...]) -> _Result:
    check_spec(spec)
    engine = _Engine(records)
    where = spec.get("where", [])
    matching = [r for r in records if all(_condition(c, _Context(r, None, engine)) for c in where)]
    names = [c["as"] for c in spec["select"]]
    rows: list[dict[str, Any]] = []

    if _is_aggregate(spec):
        group_exprs = spec.get("group_by", [])
        group_keys_json = [json.dumps(g, sort_keys=True) for g in group_exprs]
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        if group_exprs:
            for r in matching:
                key = tuple(_eval(g, _Context(r, None, engine)) for g in group_exprs)
                groups.setdefault(key, []).append(r)
        else:
            groups[()] = matching
        for key in sorted(groups, key=_sort_key_tuple):
            members = groups[key]
            out: dict[str, Any] = {}
            for column in spec["select"]:
                if "agg" in column:
                    scoped = [r for r in members
                              if all(_condition(c, _Context(r, None, engine)) for c in column.get("where", []))]
                    values = None if "expr" not in column else [_eval(column["expr"], _Context(r, None, engine)) for r in scoped]
                    out[column["as"]] = _aggregate(column["agg"], values, len(scoped))
                else:
                    expr_json = json.dumps(column["expr"], sort_keys=True)
                    if expr_json in group_keys_json:
                        out[column["as"]] = key[group_keys_json.index(expr_json)]
                    else:
                        out[column["as"]] = _eval(column["expr"], _Context(None, out, engine))
            if all(_condition(c, _Context(None, out, engine)) for c in spec.get("having", [])):
                rows.append(out)
    else:
        if spec.get("having"):
            raise GoldSpecError("having needs aggregate mode")
        for r in matching:
            out = {}
            for column in spec["select"]:
                out[column["as"]] = _eval(column["expr"], _Context(r, out, engine))
            rows.append(out)
        if spec.get("distinct"):
            seen: set[tuple[Any, ...]] = set()
            unique = []
            for out in rows:
                key = tuple(out[n] for n in names)
                if key not in seen:
                    seen.add(key)
                    unique.append(out)
            rows = unique

    for name, direction in reversed(spec.get("order_by", [])):
        rows.sort(key=lambda o, n=name: _null_first(o[n]), reverse=(direction == "desc"))
    return _Result(names, rows)


def _null_first(value: Any) -> tuple[int, Any]:
    # SQLite sorts NULL before any value in ascending order.
    if value is None:
        return (0, 0)
    if isinstance(value, int | Decimal) and not isinstance(value, bool):
        return (1, _num(value))
    return (1, value)


def _sort_key_tuple(key: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple((v is not None, str(type(v)), v if v is not None else 0) for v in key)


def compute(spec: dict[str, Any], records: tuple[dict[str, Any], ...]) -> GoldAnswer:
    """The gold answer for ``spec`` over ``records``."""
    result = _evaluate_all(spec, records)
    rows = result.rows[: spec["limit"]] if "limit" in spec else result.rows
    visible = [c["as"] for c in spec["select"] if not c.get("hidden")]
    return GoldAnswer(
        columns=visible,
        rows=[[row[name] for name in visible] for row in rows],
        ordered=bool(spec.get("ordered")),
        round=dict(spec.get("round", {})),
    )


def tie_problems(spec: dict[str, Any], records: tuple[dict[str, Any], ...]) -> list[str]:
    """Orderings whose result would depend on how ties are broken."""
    if not spec.get("order_by"):
        return []
    result = _evaluate_all(spec, records)
    keys = [tuple(row[name] for name, _ in spec["order_by"]) for row in result.rows]
    problems = []
    limit = spec.get("limit")
    if limit is not None and len(keys) > limit and keys[limit - 1] == keys[limit]:
        problems.append(f"tie at the limit boundary (row {limit} and {limit + 1}: {keys[limit]!r})")
    if spec.get("ordered"):
        upto = min(len(keys), limit) if limit is not None else len(keys)
        for i in range(1, upto):
            if keys[i - 1] == keys[i]:
                problems.append(f"tie between ordered rows {i} and {i + 1}: {keys[i]!r}")
    if any(v is None for k in keys[: limit or len(keys)] for v in k):
        problems.append("NULL in an ordering key")
    return problems


def gold_for(dataset_key: str, spec: dict[str, Any]) -> GoldAnswer:
    return compute(spec, datasets.get(dataset_key).records)
