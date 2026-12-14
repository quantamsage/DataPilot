"""Number interpretation: every column is read under one convention the data proves, or stays text.

The cases below are the contract for Phase 2 (docs/numerical-data-integrity.md):
a column is converted only when every value reads the same way under one
interpretation; ambiguous or contradictory columns stay text with a reason, and
nothing is ever rounded or guessed from the server's locale.
"""

import random
from decimal import Decimal

import pandas as pd
import pytest

from app.services.interpretation import interpret_column, parse_number_token


def _interp(values: list[str], **kwargs):
    return interpret_column(pd.Series(values, dtype=object), **kwargs)


def _numbers(result) -> list:
    return [None if pd.isna(v) else v for v in result.values.tolist()]


# --------------------------------------------------------------------------- single values


@pytest.mark.parametrize(
    ("text", "dot", "comma"),
    [
        ("1200", Decimal(1200), Decimal(1200)),
        ("12.5", Decimal("12.5"), None),
        ("0.125", Decimal("0.125"), None),
        ("1234.567", Decimal("1234.567"), None),
        ("12,5", None, Decimal("12.5")),
        ("1,50", None, Decimal("1.50")),
        ("0,125", None, Decimal("0.125")),
        ("1,234", Decimal(1234), Decimal("1.234")),  # ambiguous on its own
        ("1.234", Decimal("1.234"), Decimal(1234)),  # ambiguous on its own
        ("1,234,567", Decimal(1234567), None),
        ("1.234.567", None, Decimal(1234567)),
        ("1,234.56", Decimal("1234.56"), None),
        ("1.234,56", None, Decimal("1234.56")),
        ("1 234,5", None, Decimal("1234.5")),
        ("1 234.5", Decimal("1234.5"), None),
        ("1'234.56", Decimal("1234.56"), None),
        ("1 234", Decimal(1234), Decimal(1234)),  # space never marks decimals
        ("3e2", Decimal(300), Decimal(300)),  # no decimal mark: same either way
    ],
)
def test_body_readings(text: str, dot: Decimal | None, comma: Decimal | None) -> None:
    token = parse_number_token(text)
    assert token is not None
    assert token.readings["dot"] == dot
    assert token.readings["comma"] == comma


@pytest.mark.parametrize("text", ["1,23,456", "12..5", "1,2,3", ",5", "5,", "1.2.3,4.5", "abc", "1 2 3 4", "--5", "(5", "12-", "N/A"])
def test_not_numbers(text: str) -> None:
    token = parse_number_token(text)
    assert token is None or all(v is None for v in token.readings.values())


@pytest.mark.parametrize(
    ("text", "unit", "value"),
    [
        ("$120", "$", Decimal(120)),
        ("120 $", "$", Decimal(120)),
        ("€1.234,50", "€", None),  # comma convention, checked below
        ("KSh 1,500.00", "KSh", Decimal("1500.00")),
        ("USD 99.90", "USD", Decimal("99.90")),
        ("10%", "%", Decimal(10)),
        ("-12.5%", "%", Decimal("-12.5")),
        ("−7", None, Decimal(-7)),
        ("(1,200.50)", None, Decimal("-1200.50")),
        ("-$5.25", "$", Decimal("-5.25")),
        ("$-5.25", "$", Decimal("-5.25")),
    ],
)
def test_units_and_signs(text: str, unit: str | None, value: Decimal | None) -> None:
    token = parse_number_token(text)
    assert token is not None
    assert token.unit == unit
    if value is not None:
        assert token.readings["dot"] == value


def test_parentheses_and_sign_together_are_not_a_number() -> None:
    assert parse_number_token("(-5)") is None


# --------------------------------------------------------------------------- columns


def test_the_original_bug_is_flagged_not_guessed() -> None:
    # 1,200 + 3,450 + 10,000 is 14,650 with a decimal point and 14.65 with a decimal comma.
    result = _interp(["1,200", "3,450", "10,000"])
    assert result.detected_type == "text"
    assert result.issue == "ambiguous_number_format"
    assert result.restriction == "strict"
    assert result.values.tolist() == ["1,200", "3,450", "10,000"]  # original text kept


def test_declared_format_resolves_the_original_bug_exactly() -> None:
    result = _interp(["1,200", "3,450", "10,000"], number_format="dot_decimal")
    assert result.detected_type == "integer"
    assert _numbers(result) == [1200, 3450, 10000]
    assert sum(_numbers(result)) == 14650
    assert result.originals.tolist() == ["1,200", "3,450", "10,000"]


def test_declared_comma_decimal_reads_the_same_text_the_other_way() -> None:
    result = _interp(["1,200", "3,450", "10,000"], number_format="comma_decimal")
    assert result.detected_type == "float"
    assert _numbers(result) == [1.2, 3.45, 10.0]


def test_evidence_in_the_same_column_resolves_ambiguity() -> None:
    result = _interp(["1,200", "3,450", "10,000", "1,234.50"])
    assert result.detected_type == "float"
    assert _numbers(result) == [1200.0, 3450.0, 10000.0, 1234.5]
    assert "decimal point" in result.rule

    result = _interp(["1.200", "3.450", "12,5"])
    assert result.detected_type == "float"
    assert _numbers(result) == [1200.0, 3450.0, 12.5]
    assert "decimal comma" in result.rule


def test_contradictory_column_is_flagged() -> None:
    result = _interp(["1,5", "1,234.56"])
    assert result.detected_type == "text"
    assert result.issue == "contradictory_number_format"
    assert result.restriction == "strict"


def test_value_contradicting_the_declared_format_is_flagged() -> None:
    result = _interp(["1,234.56", "12,5"], number_format="dot_decimal")
    assert result.detected_type == "text"
    assert result.issue == "contradictory_number_format"


def test_accounting_negative_does_not_override_ambiguity() -> None:
    result = _interp(["(1,200)", "3,450"])
    assert result.detected_type == "text"
    assert result.issue == "ambiguous_number_format"

    result = _interp(["(1,200)", "3,450", "2,500.75"])
    assert _numbers(result) == [-1200.0, 3450.0, 2500.75]


def test_single_currency_is_converted_with_unit_as_written() -> None:
    result = _interp(["$120", "$340.50", "$1,000.00"])
    assert result.detected_type == "float"
    assert result.unit == "$"  # never assumed to be USD
    assert _numbers(result) == [120.0, 340.5, 1000.0]


def test_mixed_currencies_are_flagged() -> None:
    result = _interp(["$120", "KSh 500"])
    assert result.detected_type == "text"
    assert result.issue == "mixed_units"
    assert result.restriction == "strict"


def test_unit_on_some_values_only_is_flagged() -> None:
    result = _interp(["$120", "340"])
    assert result.issue == "mixed_units"
    result = _interp(["10%", "25"])
    assert result.issue == "mixed_units"


def test_percentages_are_stored_on_a_0_to_100_scale() -> None:
    result = _interp(["10%", "25%", "12.5%"])
    assert result.unit == "%"
    assert _numbers(result) == [10.0, 25.0, 12.5]
    assert 500 * _numbers(result)[0] / 100 == 50


def test_identifiers_with_leading_zeros_stay_text() -> None:
    result = _interp(["007", "123", "042"])
    assert result.detected_type == "text"
    assert result.status == "identifier"
    assert result.restriction == "identifier"
    assert result.values.tolist() == ["007", "123", "042"]


def test_too_long_integers_stay_text() -> None:
    result = _interp(["99999999999999999999"])
    assert result.detected_type == "text"
    assert result.restriction == "identifier"


def test_too_many_digits_for_exact_storage_is_flagged_not_rounded() -> None:
    result = _interp(["0.12345678901234567890", "1.5"])
    assert result.detected_type == "text"
    assert result.issue == "too_precise"


def test_missing_zero_and_negative_values() -> None:
    result = _interp(["1,234.50", "", "NA", "0", "-0.50", "null"])
    assert _numbers(result) == [1234.5, None, None, 0.0, -0.5, None]


def test_plain_numbers_keep_the_previous_behaviour_and_need_no_originals() -> None:
    result = _interp(["1", "2", "-3"])
    assert result.detected_type == "integer"
    assert result.originals is None
    result = _interp(["1.5", "2", "3e2"])
    assert result.detected_type == "float"
    assert _numbers(result) == [1.5, 2.0, 300.0]


def test_mostly_numbers_with_text_is_restricted() -> None:
    result = _interp(["10", "12.5", "unknown", "8"])
    assert result.detected_type == "text"
    assert result.restriction == "strict"
    assert result.issue == "mixed_numbers_and_text"


def test_ordinary_text_is_not_restricted() -> None:
    result = _interp(["North", "South", "East"])
    assert result.detected_type == "text"
    assert result.restriction is None


def test_no_dependence_on_the_server_locale(monkeypatch: pytest.MonkeyPatch) -> None:
    import locale

    for name in ("de_DE.UTF-8", "fr_FR.UTF-8", "C"):
        try:
            locale.setlocale(locale.LC_ALL, name)
        except locale.Error:
            continue
        assert _interp(["1,200", "3,450"]).issue == "ambiguous_number_format"
        assert _numbers(_interp(["1,5", "2,25"])) == [1.5, 2.25]
    locale.setlocale(locale.LC_ALL, "C")


# --------------------------------------------------------------------------- property tests


def _group(digits: str, sep: str) -> str:
    head = len(digits) % 3 or 3
    parts = [digits[:head]] + [digits[i : i + 3] for i in range(head, len(digits), 3)]
    return sep.join(parts)


def _render(value: Decimal, decimal_mark: str, group: str | None) -> str:
    sign = "-" if value < 0 else ""
    integer, _, fraction = f"{abs(value):f}".partition(".")
    body = _group(integer, group) if group else integer
    return sign + body + (decimal_mark + fraction if fraction else "")


@pytest.mark.parametrize("seed", range(5))
def test_random_values_round_trip_in_every_supported_convention(seed: int) -> None:
    rng = random.Random(seed)
    styles = [(".", ","), (".", " "), (".", "'"), (".", None), (",", "."), (",", " "), (",", None)]
    for _ in range(60):
        decimals = rng.choice([1, 2, 4])  # never exactly 3, which can be ambiguous on its own
        values = [
            Decimal(rng.randint(-10**9, 10**9)) / (Decimal(10) ** decimals) for _ in range(rng.randint(2, 8))
        ]
        decimal_mark, group = rng.choice(styles)
        texts = [_render(v, decimal_mark, group) for v in values]
        result = _interp(texts)
        assert result.detected_type == "float", (texts, result.reason)
        assert [Decimal(repr(x)) for x in _numbers(result)] == [v.normalize() for v in values]


@pytest.mark.parametrize("seed", range(5))
def test_ambiguous_renderings_are_never_converted_without_a_declaration(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(60):
        # 1-3 digits, one separator, exactly 3 digits: valid both ways.
        texts = [f"{rng.randint(1, 999)}{rng.choice(',.')}{rng.randint(0, 999):03d}" for _ in range(rng.randint(1, 6))]
        mark = texts[0][len(texts[0]) - 4]
        texts = [t[:-4] + mark + t[-3:] for t in texts]  # one separator style per column
        result = _interp(texts)
        readings_differ = any(
            parse_number_token(t).readings["dot"] != parse_number_token(t).readings["comma"] for t in texts
        )
        if readings_differ:
            assert result.detected_type == "text" and result.issue == "ambiguous_number_format", texts


@pytest.mark.parametrize("text", ["INV-1", "REF-123", "ORD-456", "123 INV", "XXX 100", "XTS 100"])
def test_unknown_currency_codes_are_not_numbers(text):
    assert parse_number_token(text) is None


@pytest.mark.parametrize(("text", "unit", "value"), [
    ("USD-100", "USD", Decimal(-100)),
    ("KES 1,500.00", "KES", Decimal("1500.00")),
    ("100 EUR", "EUR", Decimal(100)),
    ("GBP 12", "GBP", Decimal(12)),
    ("JPY 100", "JPY", Decimal(100)),
    ("KSh 500", "KSh", Decimal(500)),
])
def test_recognised_currency_codes_preserve_amounts(text, unit, value):
    token = parse_number_token(text)
    assert token is not None
    assert token.unit == unit
    assert token.readings["dot"] == value


def test_invoice_identifiers_remain_original_text():
    values = [f"INV-{i}" for i in range(1, 7)]
    result = _interp(values)
    assert result.detected_type == "text"
    assert result.values.tolist() == values


def test_mixed_iso_currencies_remain_restricted():
    result = _interp(["USD 100", "KES 200"])
    assert result.detected_type == "text"
    assert result.issue == "mixed_units"
    assert result.restriction == "strict"
