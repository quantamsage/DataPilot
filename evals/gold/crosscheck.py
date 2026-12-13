"""A second, independent evaluation of each gold specification, using pandas and floats.

Written separately from ``evals.gold`` (different library, different number type,
vectorised instead of record by record). It reads the same canonical records,
never a rendered file or DataPilot. Gold and cross-check must agree on every
item; a disagreement is an evaluator failure (design §3.3, step 5).

What this can and cannot catch: arithmetic, filtering, grouping, NULL handling
and ordering mistakes in either engine. It cannot catch a specification that
faithfully encodes a misreading of the question; the hand-written reference SQL,
run through the real pipeline, is the check for that.
"""

import math
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from evals import datasets


class CrossCheckError(ValueError):
    pass


def _frame(dataset: datasets.Dataset) -> pd.DataFrame:
    columns: dict[str, list[Any]] = {}
    for f in dataset.fields:
        values = [r[f.name] for r in dataset.records]
        if f.kind in ("int", "decimal"):
            columns[f.name] = [math.nan if v is None else float(v) for v in values]
        else:
            columns[f.name] = values
    return pd.DataFrame(columns)


def _month(value: Any) -> Any:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value.year:04d}-{value.month:02d}"


def _quarter(value: Any) -> Any:
    return None if value is None else f"{value.year:04d}-Q{(value.month - 1) // 3 + 1}"


def _series(expr: Any, frame: pd.DataFrame, out: pd.DataFrame | None, whole: pd.DataFrame) -> pd.Series:
    if isinstance(expr, str):
        return frame[expr]
    if "lit" in expr:
        lit = expr["lit"]
        value = float(lit) if isinstance(lit, int | float) or _is_number(lit) else lit
        return pd.Series([value] * len(frame), index=frame.index, dtype=object if isinstance(value, str) else float)
    if "col" in expr:
        return out[expr["col"]]
    if "op" in expr:
        a, b = (_series(arg, frame, out, whole).astype(float) for arg in expr["args"])
        if expr["op"] == "+":
            return a + b
        if expr["op"] == "-":
            return a - b
        if expr["op"] == "*":
            return a * b
        if expr["op"] == "/":
            return a / b.where(b != 0)
    if "fn" in expr:
        if expr["fn"] == "pct":
            a, b = (_series(arg, frame, out, whole).astype(float) for arg in expr["args"])
            return a * 100.0 / b.where(b != 0)
        inner = _series(expr["arg"], frame, out, whole)
        if expr["fn"] == "month":
            return inner.map(_month)
        if expr["fn"] == "quarter":
            return inner.map(_quarter)
        if expr["fn"] == "year":
            return inner.map(lambda d: None if d is None else float(d.year))
    if "window" in expr:
        keys = [_series(p, whole, None, whole).rename(f"__p{i}") for i, p in enumerate(expr.get("partition_by", []))]
        values = _series(expr["expr"], whole, None, whole).astype(float).rename("__v")
        table = pd.concat([*keys, values], axis=1)
        agg = table.groupby([k.name for k in keys], dropna=False)["__v"].agg(expr["window"] if expr["window"] != "avg" else "mean")
        frame_keys = pd.concat([_series(p, frame, None, whole).rename(f"__p{i}") for i, p in enumerate(expr.get("partition_by", []))], axis=1)
        return frame_keys.apply(lambda row: agg.loc[tuple(row) if len(row) > 1 else row.iloc[0]], axis=1).astype(float)
    raise CrossCheckError(f"unsupported expression {expr!r}")


def _is_number(text: Any) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _literal_like(value: Any, sample: pd.Series) -> Any:
    if isinstance(value, bool):
        return value
    non_null = sample.dropna()
    first = non_null.iloc[0] if len(non_null) else None
    if isinstance(first, date):
        return date.fromisoformat(value)
    if isinstance(first, str) and isinstance(value, str):
        return value
    if isinstance(value, int | float | str) and _is_number(value):
        return float(value)
    return value


def _mask(conds: list[Any], frame: pd.DataFrame, out: pd.DataFrame | None, whole: pd.DataFrame) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for cond in conds:
        left = _series(cond[0], frame, out, whole)
        op = cond[1]
        if op == "is_null":
            mask &= left.isna()
            continue
        if op == "not_null":
            mask &= left.notna()
            continue
        present = left.notna()
        if op == "between":
            low, high = (_literal_like(v, left) for v in cond[2])
            mask &= present & left.where(present).apply(lambda v, lo=low, hi=high: v is not None and lo <= v <= hi).astype(bool)
            continue
        if op in ("in", "not_in"):
            options = [_literal_like(v, left) for v in cond[2]]
            hit = left.isin(options)
            mask &= present & (hit if op == "in" else ~hit)
            continue
        raw = cond[2]
        right: Any = _series(raw, frame, out, whole) if isinstance(raw, dict) else _literal_like(raw, left)
        compare = {
            "=": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
        }[op]
        if isinstance(right, pd.Series):
            mask &= present & right.notna() & compare(left.astype(float), right.astype(float))
        elif isinstance(right, float):
            mask &= present & compare(left.astype(float), right)
        else:
            mask &= present & left.where(present).apply(lambda v, r=right, c=compare: v is not None and bool(c(v, r))).astype(bool)
    return mask


def _agg(fn: str, values: pd.Series | None, rows: int) -> Any:
    if fn == "count":
        return float(rows) if values is None else float(values.notna().sum())
    if fn == "count_distinct":
        return float(values.dropna().nunique())
    present = values.dropna()
    if present.empty:
        return None
    if fn == "sum":
        return float(present.astype(float).sum())
    if fn == "avg":
        return float(present.astype(float).mean())
    if fn == "min":
        return present.min()
    if fn == "max":
        return present.max()
    raise CrossCheckError(f"unknown aggregate {fn!r}")


def compute(spec: dict[str, Any], dataset: datasets.Dataset) -> tuple[list[str], list[list[Any]]]:
    """(visible column names, rows) for ``spec``; numbers as floats, months as 'YYYY-MM'."""
    whole = _frame(dataset)
    frame = whole[_mask(spec.get("where", []), whole, None, whole)]
    select = spec["select"]
    aggregate = bool(spec.get("group_by")) or any("agg" in c for c in select)

    if aggregate:
        group_exprs = spec.get("group_by", [])
        if group_exprs:
            keys = pd.concat([_series(g, frame, None, whole).rename(f"__g{i}") for i, g in enumerate(group_exprs)], axis=1)
            grouped = list(frame.groupby([keys[c] for c in keys.columns], dropna=False, sort=True))
        else:
            grouped = [((), frame)]
        out_rows = []
        for key, members in grouped:
            key = key if isinstance(key, tuple) else (key,)
            row: dict[str, Any] = {}
            for column in select:
                if "agg" in column:
                    scoped = members[_mask(column.get("where", []), members, None, whole)]
                    values = None if "expr" not in column else _series(column["expr"], scoped, None, whole)
                    row[column["as"]] = _agg(column["agg"], values, len(scoped))
                elif column["expr"] in group_exprs:
                    row[column["as"]] = key[group_exprs.index(column["expr"])]
                else:
                    current = pd.DataFrame([row])
                    value = _series(column["expr"], current, current, whole).iloc[0]
                    row[column["as"]] = None if isinstance(value, float) and math.isnan(value) else value
            out_rows.append(row)
        out = pd.DataFrame(out_rows, columns=[c["as"] for c in select])
        if spec.get("having"):
            out = out[_mask(spec["having"], out, out, whole)]
    else:
        out = pd.DataFrame(index=frame.index)
        for column in select:
            out[column["as"]] = _series(column["expr"], frame, out, whole)
        if spec.get("distinct"):
            out = out.drop_duplicates()

    if spec.get("order_by"):
        names = [n for n, _ in spec["order_by"]]
        ascending = [d == "asc" for _, d in spec["order_by"]]
        out = out.sort_values(by=names, ascending=ascending, kind="mergesort", na_position="first")
    if "limit" in spec:
        out = out.head(spec["limit"])
    visible = [c["as"] for c in select if not c.get("hidden")]
    rows = [[_plain(v) for v in record] for record in out[visible].itertuples(index=False, name=None)]
    return visible, rows


def _plain(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if hasattr(value, "item") and not isinstance(value, str | date):
        return value.item()
    return value


def _same(gold: Any, other: Any) -> bool:
    from evals.gold import Month, Quarter

    if gold is None or other is None:
        return gold is None and other is None
    if isinstance(gold, Month | Quarter):
        return str(gold) == other
    if isinstance(gold, bool) or isinstance(other, bool):
        return bool(gold) == bool(other) and isinstance(other, bool | int)
    if isinstance(gold, int | Decimal):
        if not isinstance(other, int | float):
            return False
        g = float(gold)
        return abs(g - float(other)) <= 1e-9 * max(1.0, abs(g))
    return gold == other


def disagreements(dataset_key: str, spec: dict[str, Any]) -> list[str]:
    """Differences between the Decimal gold and this pandas evaluation (empty when they agree)."""
    from evals.gold import gold_for

    dataset = datasets.get(dataset_key)
    gold = gold_for(dataset_key, spec)
    columns, rows = compute(spec, dataset)
    if columns != gold.columns:
        return [f"columns differ: {gold.columns} vs {columns}"]
    if len(rows) != len(gold.rows):
        return [f"row count differs: {len(gold.rows)} vs {len(rows)}"]
    if spec.get("order_by"):
        return [f"row {i}: {g} vs {o}" for i, (g, o) in enumerate(zip(gold.rows, rows, strict=True))
                if not all(_same(a, b) for a, b in zip(g, o, strict=True))]
    remaining = list(rows)
    problems = []
    for g in gold.rows:
        match = next((o for o in remaining if all(_same(a, b) for a, b in zip(g, o, strict=True))), None)
        if match is None:
            problems.append(f"gold row {g} not found")
        else:
            remaining.remove(match)
    return problems
