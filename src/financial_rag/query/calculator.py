"""The LLM's formulas, calculated with Decimal from numbers printed in its sources.

A formula holds numbers, + - * /, a minus before a number or a bracket, and
brackets, as in (5829 - 5735) / 5735 * 100. It is read by the small parser
below, never by eval.
"""

import re
from collections.abc import Collection
from decimal import Decimal

from financial_rag.numbers import DIGITS

# Numbers a formula may use without a source: 100 for percentages, 1 for
# a / b - 1, 2 for the average of two values, 1,000 and 1,000,000 to convert
# thousands and millions.
CONSTANTS = frozenset(Decimal(n) for n in (1, 2, 100, 1000, 1000000))

_TOKEN = re.compile(rf"\s*(?:(?P<number>{DIGITS})|(?P<operator>[-+*/()]))")


class FormulaError(ValueError):
    """A formula that can't be calculated."""


class UnsupportedNumbers(FormulaError):
    """A formula with numbers that no source prints and that aren't constants."""

    def __init__(self, numbers: list[Decimal]) -> None:
        super().__init__(
            "numbers not printed in the sources: " + ", ".join(str(n) for n in numbers)
        )
        self.numbers = numbers


def calculate(formula: str, printed: Collection[Decimal]) -> Decimal:
    """The formula's value, unrounded.

    printed: the numbers the sources print, as numbers_in gives them. Every
    number in the formula must be one of them or one of CONSTANTS.
    """
    tokens = _tokens(formula)
    numbers = [value for value in tokens if isinstance(value, Decimal)]
    unsupported = sorted(
        {n for n in numbers if n not in printed and n not in CONSTANTS}
    )
    if unsupported:
        raise UnsupportedNumbers(unsupported)
    parser = _Parser(tokens)
    value = parser.expression()
    if parser.position < len(tokens):
        raise FormulaError(f"unexpected {tokens[parser.position]} in {formula!r}")
    return value


def _tokens(formula: str) -> list[Decimal | str]:
    """Numbers as Decimal, operators and brackets as text."""
    text = formula.strip()
    if not text:
        raise FormulaError("empty formula")
    tokens: list[Decimal | str] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise FormulaError(f"unexpected {text[position:]!r} in {formula!r}")
        if match["number"]:
            tokens.append(Decimal(match["number"].replace(",", "")))
        else:
            tokens.append(match["operator"])
        position = match.end()
    return tokens


class _Parser:
    """Recursive descent: * and / before + and -, left to right."""

    def __init__(self, tokens: list[Decimal | str]) -> None:
        self.tokens = tokens
        self.position = 0

    def _peek(self) -> Decimal | str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _next(self) -> Decimal | str:
        token = self._peek()
        if token is None:
            raise FormulaError("formula ends too early")
        self.position += 1
        return token

    def expression(self) -> Decimal:
        value = self._term()
        while self._peek() in ("+", "-"):
            if self._next() == "+":
                value += self._term()
            else:
                value -= self._term()
        return value

    def _term(self) -> Decimal:
        value = self._factor()
        while self._peek() in ("*", "/"):
            if self._next() == "*":
                value *= self._factor()
            else:
                divisor = self._factor()
                if divisor == 0:
                    raise FormulaError("division by zero")
                value /= divisor
        return value

    def _factor(self) -> Decimal:
        token = self._next()
        if isinstance(token, Decimal):
            return token
        if token == "-":
            return -self._factor()
        if token == "(":
            value = self.expression()
            if self._next() != ")":
                raise FormulaError("missing )")
            return value
        raise FormulaError(f"unexpected {token}")
