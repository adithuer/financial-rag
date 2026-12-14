"""The number parser on the formats the benchmarks' tables and Docling's cells hold."""

from decimal import Decimal

import pytest

from financial_rag.numbers import (
    Number,
    numbers_in,
    parse_number,
    printed_matches,
    printed_numbers,
)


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
        # Swiss German: apostrophes group the digits.
        ("1'179'206.30", number("1179206.30")),
        ("371'981", number("371981")),
        ("1’234", number("1234")),
        ("-2'315", number("-2315")),
        ("(1'186)", number("-1186")),
        # Swiss French: spaces group them, a comma is the decimal mark.
        ("1 234", number("1234")),
        ("3 845", number("3845")),
        ("48 312,65", number("48312.65")),
        ("1\u00a0234", number("1234")),
        ("1\u202f234,5", number("1234.5")),
        ("(12 930)", number("-12930")),
        # A comma with one or two digits after it is a decimal mark.
        ("1,5", number("1.5")),
        ("12,34", number("12.34")),
        ("0,00", number("0.00")),
        # Not exactly one number.
        ("1,2345", None),
        ("1.234,5", None),
        ("1'2345", None),
        ("1 23", None),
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


def values(*texts: str) -> set[Decimal]:
    return {Decimal(text) for text in texts}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The formats parse_number reads, inside a sentence.
        ("Revenue was 5,829 in 2019.", values("5829", "2019")),
        ("Sales of $5,829.50, up from $ 5,735.", values("5829.50", "5735")),
        ("a margin of 12.3% and .5 points", values("12.3", "0.5")),
        # Absolute values: a loss in brackets, a minus sign.
        ("a loss of (1,234) and -7 and −8", values("1234", "7", "8")),
        # A Markdown table row.
        ("| Net income | 1,045 | (12) | 3.5% |", values("1045", "12", "3.5")),
        # Attached to a letter, a digit or a point: not a number of its own.
        ("Q4 FY2019 bge-m3 v1.2.3", set()),
        # A hyphen separates it.
        ("the 10-K", values("10")),
        # A decimal comma; wrongly grouped: no number, not a part of one.
        ("58,29 and 5,829x and 5,8291", values("58.29")),
        # The Swiss formats in running text and in a table row.
        ("Total assets of 371'981 and 1'179'206.30", values("371981", "1179206.30")),
        ("| Trésorerie | 48 312,65 | 39 870,20 |", values("48312.65", "39870.20")),
        ("| Stocks | 12 930 | 11 785 |", values("12930", "11785")),
        # Years next to each other stay apart.
        ("2024 2023", values("2024", "2023")),
        # Separate numbers in a list.
        ("2017, 2018 and 2019", values("2017", "2018", "2019")),
        ("no numbers here", set()),
    ],
)
def test_numbers_in(text: str, expected: set[Decimal]) -> None:
    assert numbers_in(text) == expected


def test_printed_numbers_keep_their_order_and_decimals() -> None:
    numbers = printed_numbers("1.60, then 1.6 and (1.6)")

    assert [str(n) for n in numbers] == ["1.60", "1.6", "1.6"]
    assert numbers_in("1.60, then 1.6 and (1.6)") == {Decimal("1.6")}


def test_printed_matches_keep_the_number_as_printed() -> None:
    matches = printed_matches("Sales 5,829, a loss of (1,234), -$12 and 9.5%.")

    assert matches == [
        (Decimal(5829), "5,829"),
        (Decimal(1234), "(1,234)"),
        (Decimal(12), "-$12"),
        (Decimal("9.5"), "9.5%"),
    ]
    assert printed_matches("Total -2'315 and (12 930)") == [
        (Decimal(2315), "-2'315"),
        (Decimal(12930), "(12 930)"),
    ]
    assert [value for value, _ in matches] == printed_numbers(
        "Sales 5,829, a loss of (1,234), -$12 and 9.5%."
    )
