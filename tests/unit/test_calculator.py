from decimal import Decimal

import pytest

from financial_rag.numbers import numbers_in
from financial_rag.query.calculator import (
    CONSTANTS,
    FormulaError,
    UnsupportedNumbers,
    calculate,
)

CHUNK = "| Revenue | $5,829 | $5,735 |\n| Net loss | (120) | 4.5% |"
PRINTED = numbers_in(CHUNK)


def test_the_plans_example_is_calculated_exactly() -> None:
    value = calculate("(5829 - 5735) / 5735 * 100", PRINTED)

    assert value == (Decimal(5829) - Decimal(5735)) / Decimal(5735) * Decimal(100)
    assert round(value, 2) == Decimal("1.64")


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        # * and / before + and -, left to right.
        ("5829 - 5735 * 2", Decimal(5829) - Decimal(5735) * 2),
        ("5829 / 5735 / 2", Decimal(5829) / Decimal(5735) / 2),
        ("5829 - 5735 - 120", Decimal(-26)),
        ("(5829 - 5735) * 2", Decimal(188)),
        ("((5829))", Decimal(5829)),
        # A minus before a number or a bracket.
        ("-120 + 5829", Decimal(5709)),
        ("5829 - -120", Decimal(5949)),
        ("-(5829 - 5735)", Decimal(-94)),
        # Commas in correct groups, decimals, spaces or none.
        ("5,829 - 5,735", Decimal(94)),
        ("4.5 * 2", Decimal("9.0")),
        ("5829-5735", Decimal(94)),
        # Constants without a source.
        ("(5829 + 5735) / 2", Decimal(5782)),
        ("5829 / 5735 - 1", Decimal(5829) / Decimal(5735) - 1),
        ("5829 * 1000", Decimal(5829000)),
        ("100", Decimal(100)),
    ],
)
def test_calculate(formula: str, expected: Decimal) -> None:
    assert calculate(formula, PRINTED) == expected


def test_the_constants() -> None:
    assert {Decimal(1), Decimal(2), Decimal(100), Decimal(1000), Decimal(10**6)} == (
        CONSTANTS
    )


def test_every_unsupported_number_is_listed() -> None:
    with pytest.raises(UnsupportedNumbers) as error:
        calculate("(5830 - 5735) / 12 + 5830", PRINTED)

    assert error.value.numbers == [Decimal(12), Decimal(5830)]
    assert "12, 5830" in str(error.value)


def test_a_number_differs_from_the_printed_one_by_its_scale() -> None:
    with pytest.raises(UnsupportedNumbers):
        calculate("5.829 - 5.735", PRINTED)


@pytest.mark.parametrize(
    "formula",
    [
        "",
        "   ",
        "5829 + x",
        "__import__('os')",
        "5829 ** 2",
        "5829 % 2",
        "4.5%",
        "5829 = 5829",
        "58,29 + 5735",
        "(5829 - 5735",
        "5829 - 5735)",
        "5829 5735",
        "5829 -",
        "+5829",
        "* 5829",
        "()",
    ],
)
def test_a_formula_that_cant_be_read_is_rejected(formula: str) -> None:
    with pytest.raises(FormulaError):
        calculate(formula, PRINTED)


def test_division_by_zero_is_rejected() -> None:
    with pytest.raises(FormulaError, match="division by zero"):
        calculate("5829 / (5735 - 5735)", PRINTED)
