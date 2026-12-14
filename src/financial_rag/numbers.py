"""The number a table cell holds, in the formats of US and Swiss reports.

US: commas group three digits and the point is the decimal mark (1,234.56).
Swiss German: apostrophes group them (1'234.56, also with ’). Swiss French:
spaces group them, a normal, a no-break or a narrow no-break space, and the
comma is the decimal mark (1 234,56). A comma followed by one or two digits is
a decimal mark (0,20); followed by three, it groups thousands (1,234). German
1.234,56 is not a number: it would clash with US decimals.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

# A dot leader at the start or the end of a cell: two or more dots, spaces
# allowed, or one dot with a space between it and the number. Docling leaves
# ". 536" when the leader's other dots end up in the row label's cell.
_LEADER_START = re.compile(r"^(?:\.(?:\s*\.)+\s*|\.\s+)")
_LEADER_END = re.compile(r"(?:\s*\.(?:\s*\.)+|\s+\.)$")

# A footnote mark after a number: 314,100 (1), 1,234 (a) or 9*. The number
# before it must hold a digit, so (1) alone stays a number: -1.
_FOOTNOTE = re.compile(r"(?P<number>.*[0-9].*?)\s*(?:\([0-9]{1,2}\)|\([A-Za-z]\)|\*+)")

# US formats only; the calculator reads formulas with it, whose numbers
# spaces separate.
DIGITS = r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+"
_APOSTROPHES = "'’"
_SPACES = " \u00a0\u202f"
_COMMA_DECIMAL = r"[0-9]+,[0-9]{1,2}(?![0-9])"
# Every format, the Swiss ones first: 1'234 and 1 234 would otherwise end
# after their first group.
_ANY_DIGITS = (
    rf"[0-9]{{1,3}}(?:[{_APOSTROPHES}][0-9]{{3}})+(?:\.[0-9]+)?"
    rf"|[0-9]{{1,3}}(?:[{_SPACES}][0-9]{{3}})+(?:,[0-9]+)?"
    rf"|[0-9]{{1,3}}(?:,[0-9]{{3}})+(?:\.[0-9]+)?"
    rf"|{_COMMA_DECIMAL}"
    r"|[0-9]+(?:\.[0-9]+)?|\.[0-9]+"
)
# A number inside running text: not attached to a letter, a digit or a
# decimal point (Q4, FY2019, bge-m3), and not part of a wrongly grouped one
# (5,8291). A comma or point that ends a sentence may follow it.
_IN_TEXT = re.compile(rf"(?<![\w.])(?<![0-9],)(?:{_ANY_DIGITS})(?![\w]|[.,][0-9])")
_NUMBER = re.compile(
    rf"""
    (?:\$\s*)?                        # $ first: $ 5,735, $(1,234), $-1,234
    (?:
        \(\s*(?:\$\s*)?               # (1,234) is negative; ($1,234), ( 26)
        (?P<in_parentheses>{_ANY_DIGITS})
        (?:\s*%)?\s*\)                # (5%), (156,188 )
    |
        (?P<sign>[-+−])?         # -1,234, −1,234 (U+2212) or +9.9%
        (?:\$\s*)?                    # -$1,234
        (?P<plain>{_ANY_DIGITS})
    )
    (?:\s*%)?                         # 12.3%, (5)%
    (?:\s*\$)?                        # 1,234 $
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Number:
    # Signed, as printed: 12.3% is 12.3.
    value: Decimal
    percent: bool


def parse_number(text: str) -> Number | None:
    """The one number a table cell holds.

    None for no value (empty, a dash, N/A, NM) and for anything that isn't
    exactly one number: words, two numbers, a scale word as in $9.9 billion, or
    an en or em dash before a number, whose sign would be a guess.
    """
    # Any whitespace, a non-breaking space too, becomes one space.
    text = " ".join(text.split())
    text = _LEADER_END.sub("", _LEADER_START.sub("", text))
    footnote = _FOOTNOTE.fullmatch(text)
    if footnote:
        text = footnote["number"]
    match = _NUMBER.fullmatch(text)
    if match is None or text.count("$") > 1 or text.count("%") > 1:
        return None
    value = _decimal(match["in_parentheses"] or match["plain"])
    if match["in_parentheses"] or match["sign"] in ("-", "−"):
        value = -value
    return Number(value=value, percent="%" in text)


def printed_numbers(text: str) -> list[Decimal]:
    """The absolute value of every number printed in a text, in order.

    Without signs: a loss printed as (1,234) and a formula's -1234 or 1234 are
    the same number. A percent sign is ignored, so 12.3% gives 12.3. Each keeps
    its decimals as printed: 1.60 stays 1.60.
    """
    return [abs(_decimal(match[0])) for match in _IN_TEXT.finditer(text)]


def printed_matches(text: str) -> list[tuple[Decimal, str]]:
    """Each number printed_numbers finds, with its text as printed: with a
    sign, $ or % directly attached, and the parentheses of a negative number,
    such as "(1,234)"."""
    matches = []
    for match in _IN_TEXT.finditer(text):
        start, end = match.span()
        if text[start - 1 : start] == "$":
            start -= 1
        if text[start - 1 : start] in ("-", "−"):
            start -= 1
        if text[end : end + 1] == "%":
            end += 1
        if text[start - 1 : start] == "(" and text[end : end + 1] == ")":
            start, end = start - 1, end + 1
        matches.append((abs(_decimal(match[0])), text[start:end]))
    return matches


def _decimal(digits: str) -> Decimal:
    """The value of digits in one of the formats: its grouping marks removed,
    a decimal comma made a point."""
    if any(mark in digits for mark in _APOSTROPHES):
        return Decimal(re.sub(f"[{_APOSTROPHES}]", "", digits))
    if any(space in digits for space in _SPACES):
        return Decimal(re.sub(f"[{_SPACES}]", "", digits).replace(",", "."))
    if re.fullmatch(_COMMA_DECIMAL, digits):
        return Decimal(digits.replace(",", "."))
    return Decimal(digits.replace(",", ""))


def numbers_in(text: str) -> set[Decimal]:
    """The numbers printed_numbers finds, each once."""
    return set(printed_numbers(text))
