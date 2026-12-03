"""The number parser on the formats the benchmarks' tables and Docling's cells hold."""

from decimal import Decimal

import pytest

from financial_rag.numbers import Number, parse_number


def number(value: str) -> Number:
    return Number(value=Decimal(value), percent=False)


def percent(value: str) -> Number:
    return Number(value=Decimal(value), percent=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Plain.
        ("9", number("9")),
        ("0", number("0")),
        ("1,234", number("1234")),
        ("1,234,567", number("1234567")),
        ("1.5", number("1.5")),
        ("1,234.56", number("1234.56")),
        (".9", number("0.9")),
        ("1234", number("1234")),
        ("  1,234\n", number("1234")),
        (" 1,234 ", number("1234")),
        # Currency.
        ("$1,234", number("1234")),
        ("$ 5,735", number("5735")),
        ("$1.5", number("1.5")),
        ("1,234 $", number("1234")),
        # Negative.
        ("(1,234)", number("-1234")),
        ("(0.5)", number("-0.5")),
        ("$(1,234)", number("-1234")),
        ("$ (1,234)", number("-1234")),
        ("($1,234)", number("-1234")),
        ("(1,234) $", number("-1234")),
        # Spaces inside the parentheses, as on 8 FinQA pages.
        ("( 26)", number("-26")),
        ("(156,188 )", number("-156188")),
        ("($0.3\t)", number("-0.3")),
        ("$( 26)", number("-26")),
        ("-1,234", number("-1234")),
        ("−1,234", number("-1234")),
        ("-$1,234", number("-1234")),
        ("$-1,234", number("-1234")),
        # Plus.
        ("+9.9", number("9.9")),
        ("+9.9%", percent("9.9")),
        # Percent: the value as printed.
        ("12.3%", percent("12.3")),
        ("12.3 %", percent("12.3")),
        ("(5)%", percent("-5")),
        ("(5.5) %", percent("-5.5")),
        ("(5%)", percent("-5")),
        ("-5%", percent("-5")),
        # Footnote marks after a number.
        ("314,100 (1)", number("314100")),
        ("314,100(12)", number("314100")),
        ("1,234 (a)", number("1234")),
        ("(1,234) (b)", number("-1234")),
        ("$ 34 (1)", number("34")),
        ("9*", number("9")),
        ("12.3%*", percent("12.3")),
        # Without a number before it, (1) is the number: -1.
        ("(1)", number("-1")),
        ("(12)", number("-12")),
        ("$ (1)", number("-1")),
        # Dot leaders.
        (". . . . 9.9", number("9.9")),
        ("......1,234", number("1234")),
        ("1,234 . . .", number("1234")),
        ("1.5..", number("1.5")),
        # One dot left of a leader whose other dots are in the label's cell.
        (". 536", number("536")),
        (". $ 2,472", number("2472")),
        (". $(13,332)", number("-13332")),
        ("1,234 .", number("1234")),
        # No value.
        ("", None),
        ("   ", None),
        ("-", None),
        ("–", None),
        ("—", None),
        ("$—", None),
        ("$ —", None),
        ("$-", None),
        ("N/A", None),
        ("n/a", None),
        ("NM", None),
        (". . . .", None),
        (".", None),
        # Not exactly one number.
        ("1,5", None),
        ("12,34", None),
        ("1,2345", None),
        ("1 234", None),
        ("1.234,5", None),
        ("9 9", None),
        ("2024 2023", None),
        ("1-3", None),
        ("$9.9 billion", None),
        ("10x", None),
        ("Owned", None),
        ("$$1", None),
        ("(5%)%", None),
        # Unbalanced parentheses, or a sign with them.
        ("(1,234", None),
        ("1,234)", None),
        ("-(1,234)", None),
        ("(-1,234)", None),
        # An en or em dash before a number: its sign would be a guess.
        ("–1,234", None),
        ("—1,234", None),
    ],
)
def test_parse_number(text: str, expected: Number | None) -> None:
    assert parse_number(text) == expected


def test_the_value_is_exact() -> None:
    parsed = parse_number("0.1")

    assert parsed is not None
    assert parsed.value + parsed.value + parsed.value == Decimal("0.3")
