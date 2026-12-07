"""The answer guard: every number in an answer is printed in a source or calculated.

It proves that a number is there, not that it comes from the right row, year
or unit; step 20 measures those errors.
"""

from collections.abc import Collection
from decimal import Decimal

from financial_rag.numbers import printed_numbers


def unsupported_numbers(
    answer: str, printed: Collection[Decimal], calculated: Decimal | None
) -> list[Decimal]:
    """The numbers in the answer that nothing supports, sorted; empty if it passes.

    printed: the numbers of the cited chunks and of the question, as
    numbers_in gives them. A number in the answer must equal one of them, or
    the calculator's result rounded to the decimals the answer shows. Signs
    don't count: "a decrease of 1.64%" is supported by -1.639.
    """
    return sorted(
        {
            number
            for number in printed_numbers(answer)
            if number not in printed and not _rounds_to(calculated, number)
        }
    )


def _rounds_to(calculated: Decimal | None, number: Decimal) -> bool:
    """Whether number is calculated, rounded to number's decimals.

    Within half a unit of number's last digit, so rounding half up and half
    to even both pass.
    """
    if calculated is None:
        return False
    # An int for every number printed_numbers finds, which are all finite.
    exponent = number.as_tuple().exponent
    assert isinstance(exponent, int)
    half_unit = Decimal(5).scaleb(exponent - 1)
    return abs(abs(calculated) - number) <= half_unit
