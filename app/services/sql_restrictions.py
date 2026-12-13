"""Enforce column restrictions in AI-generated SQL.

Some columns hold text that only looks numeric: values whose number or date
format could not be confirmed at upload ("1,200" could be 1200 or 1.2), mixed
currencies, values too precise to store exactly, or datasets uploaded before
formats were checked. SQLite will happily do arithmetic on such text by reading
its numeric prefix (``'1,200' + 0`` is 1), so telling the AI not to is not
enough: the validator refuses those queries.

A restricted column may only be

* selected (also through ``LOWER``/``UPPER``/``TRIM``/``COALESCE``/``CASE``
  results, parentheses and aliases);
* grouped by (``GROUP BY``, window ``PARTITION BY``);
* counted (``COUNT(col)``, ``COUNT(DISTINCT col)``);
* matched against exact text: ``=``, ``<>``, ``IS``, ``IN``, ``LIKE``, ``GLOB``
  and ``CASE col WHEN ...`` against string literals, ``NULL`` or another
  restricted column.

Identifier columns (leading zeros, very long integers) may also be sorted and
used in ``MIN``/``MAX``, which order text the way people expect for codes.

Everything else is refused: arithmetic and unary signs, ``CAST``, every other
function (``SUM``, ``AVG``, ``TOTAL``, ``ABS``, ``REPLACE``, ``printf``...),
numeric literals, ``<``/``>``/``BETWEEN``, using the value as a condition, and
sorting.

Restrictions follow the value, not just the name: aliases (``revenue AS r``),
CTE column lists (``WITH t(x) AS (SELECT revenue ...)``), sub-queries, scalar
sub-queries, ``SELECT *`` and ``ORDER BY 2`` are all tracked. Tracking is by
name, so a different column that happens to share a restricted name is
restricted too: refusing a valid query is the safe failure here.
"""

from collections.abc import Iterable, Mapping

from sqlglot import exp

STRICT = "strict"
IDENTIFIER = "identifier"

# Wrappers that pass a value through unchanged (for this purpose).
_TRANSPARENT = (exp.Paren, exp.Alias, exp.Lower, exp.Upper, exp.Trim, exp.Coalesce)
# Comparisons that compare text exactly.
_EXACT_COMPARISONS = (exp.EQ, exp.NEQ, exp.NullSafeEQ, exp.NullSafeNEQ, exp.Is)
_PATTERN_MATCHES = (exp.Like, exp.ILike, exp.Glob)

_DESCRIPTIONS: dict[type[exp.Expression], str] = {
    exp.Ordered: "sorting (ORDER BY)",
    exp.Cast: "CAST",
    exp.Where: "a condition on its own",
    exp.Having: "a condition on its own",
    exp.Not: "a condition on its own",
    exp.And: "a condition on its own",
    exp.Or: "a condition on its own",
    exp.Between: "a range comparison (BETWEEN)",
    exp.GT: "a numeric comparison (>)",
    exp.GTE: "a numeric comparison (>=)",
    exp.LT: "a numeric comparison (<)",
    exp.LTE: "a numeric comparison (<=)",
    exp.Neg: "arithmetic (unary minus)",
    exp.Pos: "arithmetic (unary plus)",
    exp.Add: "arithmetic (+)",
    exp.Sub: "arithmetic (-)",
    exp.Mul: "arithmetic (*)",
    exp.Div: "arithmetic (/)",
    exp.Mod: "arithmetic (%)",
    exp.DPipe: "string building (||)",
}


class RestrictedColumnError(Exception):
    """A restricted column was used in a way that could give a wrong answer."""


def _merge(a: str | None, b: str | None) -> str | None:
    if STRICT in (a, b):
        return STRICT
    return a or b


def _is_string_or_null(node: exp.Expression) -> bool:
    node = _unwrap(node)
    return isinstance(node, exp.Null) or (isinstance(node, exp.Literal) and node.is_string)


def _is_star(node: exp.Expression) -> bool:
    return isinstance(node, exp.Star) or (isinstance(node, exp.Column) and isinstance(node.this, exp.Star))


def _has_star(query: exp.Expression) -> bool:
    if isinstance(query, exp.Subquery):
        return _has_star(query.this)
    if isinstance(query, exp.SetOperation):
        return _has_star(query.this) or _has_star(query.expression)
    if isinstance(query, exp.Select):
        return any(_is_star(p) for p in query.expressions)
    return False


def _unwrap(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


class _Checker:
    def __init__(self, root: exp.Expression, restricted: Mapping[str, str]) -> None:
        self.root = root
        self.tainted: dict[str, str] = {name.lower(): kind for name, kind in restricted.items()}
        # What "*" may carry: the strongest restriction among the dataset's columns.
        self.star_kind: str | None = None
        for kind in self.tainted.values():
            self.star_kind = _merge(self.star_kind, kind)

    # ----------------------------------------------------------------- taint of values

    def value_taint(self, node: exp.Expression | None) -> str | None:
        """Restriction carried by the *value* of ``node`` (None if the value is safe)."""
        if node is None:
            return None
        if _is_star(node):
            return self.star_kind
        if isinstance(node, exp.Column):
            return self.tainted.get(node.name.lower())
        if isinstance(node, (exp.Paren, exp.Alias, exp.Lower, exp.Upper, exp.Trim)):
            return self.value_taint(node.this)
        if isinstance(node, exp.Coalesce):
            kind = self.value_taint(node.this)
            for arg in node.expressions:
                kind = _merge(kind, self.value_taint(arg))
            return kind
        if isinstance(node, exp.Case):
            kind = self.value_taint(node.args.get("default"))
            for branch in node.args.get("ifs") or []:
                kind = _merge(kind, self.value_taint(branch.args.get("true")))
            return kind
        if isinstance(node, exp.If):
            return _merge(self.value_taint(node.args.get("true")), self.value_taint(node.args.get("false")))
        if isinstance(node, exp.Subquery) and isinstance(node.this, (exp.Select, exp.SetOperation)):
            kinds = self.projection_taints(node.this)
            return kinds[0] if kinds else None
        return None

    def projection_taints(self, query: exp.Expression) -> list[str | None]:
        """Restriction of each output column of a SELECT / UNION, by position."""
        if isinstance(query, exp.Subquery):
            return self.projection_taints(query.this)
        if isinstance(query, exp.SetOperation):
            left = self.projection_taints(query.this)
            right = self.projection_taints(query.expression)
            width = max(len(left), len(right))
            left += [None] * (width - len(left))
            right += [None] * (width - len(right))
            return [_merge(a, b) for a, b in zip(left, right)]
        if isinstance(query, exp.Select):
            return [self.value_taint(p) for p in query.expressions]
        return []

    def propagate(self) -> None:
        """Spread restrictions to every name the restricted values are known by."""
        changed = True
        while changed:
            changed = False
            for alias in self.root.find_all(exp.Alias):
                changed |= self._taint_name(alias.alias, self.value_taint(alias.this))
            for table_alias in self.root.find_all(exp.TableAlias):
                columns = table_alias.args.get("columns") or []
                source = table_alias.parent
                if not columns or not isinstance(source, (exp.CTE, exp.Subquery)):
                    continue
                kinds = self.projection_taints(source.this)
                star = _has_star(source.this)
                for position, column in enumerate(columns):
                    if star:
                        kind = self.star_kind  # positions are unknown behind "*": assume the worst
                    else:
                        kind = kinds[position] if position < len(kinds) else None
                    changed |= self._taint_name(column.name, kind)

    def _taint_name(self, name: str, kind: str | None) -> bool:
        if not name or kind is None:
            return False
        key = name.lower()
        merged = _merge(self.tainted.get(key), kind)
        if merged == self.tainted.get(key):
            return False
        self.tainted[key] = merged  # type: ignore[assignment]
        return True

    # ----------------------------------------------------------------- contexts

    def check(self) -> None:
        self.propagate()
        if not self.tainted:
            return
        for column in self.root.find_all(exp.Column):
            if _is_star(column):
                continue
            kind = self.tainted.get(column.name.lower())
            if kind is not None:
                self._check_use(column, column.name, kind)
        self._check_ordinals()

    def _check_use(self, node: exp.Expression, name: str, kind: str) -> None:
        """Climb from a restricted value to the place that consumes it; refuse unsafe consumers."""
        while True:
            parent = node.parent
            key = node.arg_key
            if parent is None:
                return
            if isinstance(parent, _TRANSPARENT):
                node = parent
                continue
            if isinstance(parent, exp.If) and key in ("true", "false"):
                node = parent
                if isinstance(parent.parent, exp.Case) and parent.arg_key == "ifs":
                    node = parent.parent
                continue
            if isinstance(parent, exp.Case) and key == "default":
                node = parent
                continue
            break

        if isinstance(parent, exp.Select) and key == "expressions":
            self._check_projection(node, parent, name, kind)
            return
        if isinstance(parent, exp.Group) or (isinstance(parent, exp.Window) and key == "partition_by"):
            return
        if isinstance(parent, exp.Count):
            return
        if isinstance(parent, exp.Distinct) and isinstance(parent.parent, exp.Count):
            return
        if isinstance(parent, _EXACT_COMPARISONS):
            other = parent.expression if key == "this" else parent.this
            if _is_string_or_null(other) or self.value_taint(other) is not None:
                return
            self._refuse(name, kind, "a comparison with a number or a non-text value")
        if isinstance(parent, _PATTERN_MATCHES) and key == "this":
            if _is_string_or_null(parent.expression):
                return
            self._refuse(name, kind, "a pattern match against something other than a text pattern")
        if isinstance(parent, exp.In) and key == "this":
            if parent.args.get("query") is not None:
                if self.value_taint(parent.args["query"]) is not None:
                    return
            elif all(_is_string_or_null(e) for e in parent.expressions):
                return
            self._refuse(name, kind, "IN with values that are not text")
        if isinstance(parent, exp.Case) and key == "this":
            if all(_is_string_or_null(branch.this) for branch in parent.args.get("ifs") or []):
                return
            self._refuse(name, kind, "CASE with values that are not text")
        if kind == IDENTIFIER and isinstance(parent, (exp.Ordered, exp.Min, exp.Max)):
            return
        self._refuse(name, kind, self._describe(parent))

    def _check_projection(self, node: exp.Expression, select: exp.Select, name: str, kind: str) -> None:
        """Selecting is fine, but a scalar sub-query's value keeps being checked where it is used."""
        query: exp.Expression = select
        while isinstance(query.parent, exp.SetOperation):
            query = query.parent
        holder = query.parent
        if holder is None or isinstance(holder, (exp.CTE, exp.Exists)):
            relation = holder is not None and isinstance(holder, exp.CTE)
        elif isinstance(holder, exp.Subquery):
            if isinstance(holder.parent, (exp.From, exp.Join)) or holder.parent is None:
                relation = True
            elif isinstance(holder.parent, exp.In) and holder.arg_key == "query":
                # "x IN (SELECT restricted ...)": only text against text.
                if self.value_taint(holder.parent.this) is None:
                    self._refuse(name, kind, "IN with a value that is not restricted text")
                return
            elif isinstance(holder.parent, exp.Exists):
                return
            else:
                self._check_use(holder, name, kind)  # scalar sub-query: follow its value
                return
        else:
            relation = False
        if relation and not isinstance(node, (exp.Column, exp.Alias)):
            raise RestrictedColumnError(
                f"Give the expression using “{name}” in the sub-query an alias (… AS name) "
                "so its restrictions can be followed."
            )

    def _check_ordinals(self) -> None:
        for order in self.root.find_all(exp.Order):
            query = order.parent
            if not isinstance(query, (exp.Select, exp.SetOperation)):
                continue
            kinds = self.projection_taints(query)
            star = _has_star(query)
            for ordered in order.expressions:
                target = _unwrap(ordered.this)
                if isinstance(target, exp.Literal) and not target.is_string:
                    try:
                        position = int(target.this)
                    except ValueError:
                        continue
                    if star:
                        kind = self.star_kind  # cannot tell which column "*" puts there
                    else:
                        kind = kinds[position - 1] if 0 < position <= len(kinds) else None
                    if kind == STRICT:
                        self._refuse(f"column {position}", kind, "sorting (ORDER BY)")

    @staticmethod
    def _describe(node: exp.Expression) -> str:
        for node_type, text in _DESCRIPTIONS.items():
            if type(node) is node_type:
                return text
        if isinstance(node, exp.Func):
            name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            return f"the function {name.upper()}()"
        return f"this expression ({node.key.upper()})"

    @staticmethod
    def _refuse(name: str, kind: str, use: str) -> None:
        if kind == IDENTIFIER:
            why = (
                "it holds identifiers or codes (for example with leading zeros), which are labels, not quantities. "
                "It can be selected, counted, grouped, sorted, matched against exact text and used in MIN/MAX"
            )
        else:
            why = (
                "its values are stored as text because their number or date format could not be confirmed, "
                "so calculations, numeric comparisons and sorting would give wrong answers. It can be selected, "
                "counted (COUNT), grouped (GROUP BY) and matched against exact text (=, IN, LIKE)"
            )
        raise RestrictedColumnError(f"“{name}” cannot be used in {use}: {why}.")


def check_restricted_columns(root: exp.Expression, restricted: Mapping[str, str] | Iterable[str]) -> None:
    """Raise RestrictedColumnError if ``root`` uses a restricted column unsafely.

    ``restricted`` maps column name -> "strict" | "identifier" (an iterable of
    names means all strict).
    """
    if not isinstance(restricted, Mapping):
        restricted = {name: STRICT for name in restricted}
    if not restricted:
        return
    _Checker(root, restricted).check()
