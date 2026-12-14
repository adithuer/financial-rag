from decimal import Decimal

import pytest

from financial_rag.query.extract import Extracted, check_value
from financial_rag.query.prompts import LlmValue, Source

BALANCE = (
    "Consolidated balance sheet (in millions of USD)\n"
    "| | December 31, 2022 | December 31, 2021 |\n"
    "| --- | --- | --- |\n"
    "| Total shareholders' equity | (6,003) | (4,601) |\n"
    "| Total assets | 50,436 | 53,854 |"
)
SOURCES = [
    Source(1, "Acme Corp", 2022, 3, 3, "text", "Acme sells anvils since 1998."),
    Source(2, "Acme Corp", 2022, 47, 48, "table", BALANCE),
]
DOCUMENT = 9


def value(
    printed: str = "(6,003)",
    source: int | None = 2,
    scale: str = "millions",
    currency: str = "USD",
    fiscal_year: int | None = 2022,
    found: bool = True,
) -> LlmValue:
    return LlmValue.model_validate(
        {
            "found": found,
            "source": source,
            "printed": printed,
            "scale": scale,
            "currency": currency,
            "fiscal_year": fiscal_year,
        }
    )


def test_a_checked_value_is_found_in_whole_units_on_its_sources_page() -> None:
    assert check_value(value(), SOURCES, 2022, DOCUMENT) == Extracted(
        "found",
        DOCUMENT,
        value=Decimal(-6_003_000_000),
        currency="USD",
        page=47,
        printed="(6,003)",
    )


def test_spaces_and_the_currencys_case_dont_matter() -> None:
    found = check_value(value(" 50,436 ", currency="usd "), SOURCES, 2022, DOCUMENT)
    assert (found.status, found.value, found.currency) == (
        "found",
        Decimal(50_436_000_000),
        "USD",
    )


def test_not_found() -> None:
    reply = value("", source=None, scale="", currency="", fiscal_year=None, found=False)
    assert check_value(reply, SOURCES, 2022, DOCUMENT) == Extracted(
        "not_found", DOCUMENT
    )


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        (value(source=7), "cites source 7, which it wasn't given"),
        (value(source=1), "the value isn't printed in its source"),
        (value("(6,004)"), "the value isn't printed in its source"),
        # Printed as (6,003): the sign would be lost.
        (value("6,003"), "the value isn't printed in its source"),
        (value("-6,003"), "the value isn't printed in its source"),
        # Part of 50,436.
        (value("0,436"), "the value isn't printed in its source"),
        (value("(4,601)", fiscal_year=2021), "the value is for fiscal year 2021"),
        (value("December 31"), "the value isn't one amount"),
        (value(scale=""), "no scale"),
        (value(scale="thousands"), "the scale thousands isn't stated in the source"),
        (value(currency=" "), "no currency"),
    ],
    ids=[
        "unknown source",
        "other source",
        "other number",
        "sign lost",
        "other sign",
        "part of a number",
        "other year",
        "not an amount",
        "no scale",
        "other scale",
        "no currency",
    ],
)
def test_a_value_that_fails_a_check_is_unclear(reply: LlmValue, problem: str) -> None:
    result = check_value(reply, SOURCES, 2022, DOCUMENT)
    assert (result.status, result.problem, result.value) == ("unclear", problem, None)
    assert result.printed == reply.printed


def test_the_fiscal_year_must_be_printed_in_the_source() -> None:
    sources = [Source(1, "Acme Corp", 2022, 5, 5, "text", "Total equity: (6,003).")]
    result = check_value(value(source=1, scale="units"), sources, 2022, DOCUMENT)
    assert result.problem == "the fiscal year isn't printed in the source"


def test_units_need_no_scale_word() -> None:
    sources = [Source(1, "Acme Corp", 2022, 5, 5, "text", "In 2022, equity was 120.")]
    result = check_value(value("120", source=1, scale="units"), sources, 2022, 9)
    assert (result.status, result.value) == ("found", Decimal(120))


def test_a_value_in_a_swiss_format_is_found() -> None:
    sources = [
        Source(
            1,
            "Alpine Example Holding AG",
            2024,
            1,
            1,
            "table",
            "in CHF thousands\n| | 2024 | 2023 |\n| Total equity | 182'536 | 166'414 |",
        )
    ]
    found = check_value(
        value("182'536", source=1, scale="thousands", currency="CHF", fiscal_year=2024),
        sources,
        2024,
        DOCUMENT,
    )

    assert (found.status, found.value, found.page) == (
        "found",
        Decimal(182_536_000),
        1,
    )
