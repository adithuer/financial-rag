from decimal import Decimal

import pytest

from financial_rag.numbers import numbers_in
from financial_rag.query.guard import unsupported_numbers

CHUNK = "| Hotels | F19 | F18 |\n| Sales | 1,671 | 1,612 |\n| EBIT | (261) | 4.5% |"
QUESTION = "What is the average sales for the financial years 2019 and 2018?"
PRINTED = numbers_in(CHUNK) | numbers_in(QUESTION)
# (5829 - 5735) / 5735 * 100
GROWTH = Decimal("1.639058413251961639058413252")


def test_an_answer_without_numbers_passes() -> None:
    assert unsupported_numbers("The report doesn't say.", PRINTED, None) == []


@pytest.mark.parametrize(
    "answer",
    [
        "Sales were 1,671.",
        "Sales were $1,671 million.",
        "Sales were 1671.",
        "Sales were 1,671.00 million.",
        "EBIT was -261.",
        "EBIT was a loss of $(261) million.",
        "The margin was 4.5%.",
        # Numbers from the question.
        "Average sales for 2019 and 2018 were 1,641.5.",
    ],
)
def test_printed_numbers_pass_in_any_format(answer: str) -> None:
    assert unsupported_numbers(answer, PRINTED, Decimal("1641.5")) == []


@pytest.mark.parametrize("shown", ["1.639", "1.64", "1.6", "2"])
def test_the_calculated_value_passes_rounded_to_the_decimals_shown(
    shown: str,
) -> None:
    answer = f"Revenue grew by {shown}%."

    assert unsupported_numbers(answer, PRINTED, GROWTH) == []
    assert unsupported_numbers(f"Revenue fell by {shown}%.", PRINTED, -GROWTH) == []


def test_rounding_half_up_and_half_to_even_both_pass() -> None:
    assert unsupported_numbers("2.5 and 2.6", PRINTED, Decimal("2.55")) == []


@pytest.mark.parametrize(
    "shown",
    [
        # Rounded wrongly.
        "1.65",
        "1.63",
        "1.7",
        # More decimals than the value has right.
        "1.6400",
        # Another scale: a share, not a percentage.
        "0.0164",
        "164",
    ],
)
def test_a_wrong_calculated_value_is_unsupported(shown: str) -> None:
    answer = f"Revenue grew by {shown}%."

    assert unsupported_numbers(answer, PRINTED, GROWTH) == [Decimal(shown)]


def test_a_printed_number_at_another_scale_is_unsupported() -> None:
    assert unsupported_numbers("Sales were $1.671 billion.", PRINTED, None) == [
        Decimal("1.671")
    ]


def test_a_constant_in_the_answer_is_unsupported() -> None:
    assert unsupported_numbers("Sales were 1,000 million.", PRINTED, None) == [
        Decimal(1000)
    ]


def test_without_a_calculation_only_printed_numbers_pass() -> None:
    answer = "Average sales were 1,641.5."

    assert unsupported_numbers(answer, PRINTED, None) == [Decimal("1641.5")]


def test_every_unsupported_number_is_listed_once() -> None:
    answer = "Sales were 1,700 in 2017, up 12% from 1,700, and 1,671 in 2019."

    assert unsupported_numbers(answer, PRINTED, None) == [
        Decimal(12),
        Decimal(1700),
        Decimal(2017),
    ]


@pytest.mark.parametrize("answer", ["Total assets were 371,981.", "They were 371'981."])
def test_a_swiss_source_supports_the_number_in_either_format(answer: str) -> None:
    printed = numbers_in("| Total assets | 371'981 | 365'917 |")

    assert unsupported_numbers(answer, printed, None) == []
