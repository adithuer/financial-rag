"""Each kind of answer as Open WebUI shows it."""

from financial_rag.api.render import render
from financial_rag.query.prompts import Source
from financial_rag.query.rag import RagAnswer

SALES = Source(
    1,
    "Acme Corp",
    2019,
    12,
    12,
    "table",
    "| Net sales | 5,829 | 5,735 | 5,512 |\n| Year | 2019 | 2018 | 2017 |",
)
LOSS = Source(2, "Acme Corp", 2019, 30, 31, "text", "A net loss of (1,234) in 2019.")


def test_an_answer_with_a_formula_shows_its_numbers_as_printed() -> None:
    answer = RagAnswer(
        kind="answer",
        text="Acme's sales grew by 1.64% from 2018 to 2019.",
        unit="%",
        formula="(5829 - 5735) / 5735 * 100",
        sources=[SALES],
    )

    assert render(answer) == (
        "Acme's sales grew by 1.64% from 2018 to 2019.\n"
        "\n"
        "Unit: % · Formula: (5829 - 5735) / 5735 * 100\n"
        "\n"
        "Sources:\n"
        "[1] Acme Corp, 2019, page 12: 5,829; 5,735"
    )


def test_without_a_formula_a_source_shows_the_answers_number() -> None:
    answer = RagAnswer(
        kind="answer",
        text="Acme had a net loss of 1,234 in 2019.",
        unit="USD millions",
        number="-1,234",
        sources=[LOSS, SALES],
    )

    assert render(answer).splitlines()[2:] == [
        "Unit: USD millions",
        "",
        "Sources:",
        "[2] Acme Corp, 2019, pages 30–31: (1,234)",
        "[1] Acme Corp, 2019, page 12",
    ]


def test_a_swiss_source_shows_the_number_as_it_prints_it() -> None:
    source = Source(
        3,
        "Alpine Example Holding AG",
        2024,
        1,
        1,
        "table",
        "| Total assets | 371'981 |",
    )
    answer = RagAnswer(
        kind="answer",
        text="Total assets were 371,981 thousand CHF.",
        unit="CHF thousands",
        number="371,981",
        sources=[source],
    )

    assert render(answer).endswith(
        "[3] Alpine Example Holding AG, 2024, page 1: 371'981"
    )


def test_not_found() -> None:
    assert render(RagAnswer(kind="not_found")) == (
        "The documents don't contain the answer."
    )


def test_sources_only_lists_where_the_sources_are() -> None:
    answer = RagAnswer(kind="sources_only", sources=[SALES, LOSS])

    assert render(answer) == (
        "I couldn't give a checked answer. These are the sources I read:\n"
        "[1] Acme Corp, 2019, page 12\n"
        "[2] Acme Corp, 2019, pages 30–31"
    )


def test_a_source_without_company_or_year() -> None:
    source = Source(3, None, None, 4, 4, "text", "Text.")

    assert render(RagAnswer(kind="sources_only", sources=[source])).endswith(
        "\n[3] Unknown company, page 4"
    )


def test_several_matching_companies_are_asked_back() -> None:
    answer = RagAnswer(
        kind="ask_company", candidates=["Acme Corp", "Acme Inc", "Acme Ltd"]
    )

    assert (
        render(answer) == "Which company do you mean: Acme Corp, Acme Inc or Acme Ltd?"
    )


def test_an_answer_about_all_companies_is_shown_as_written() -> None:
    text = "Total equity ...: 1 of 3 companies match.\nNo data (1):\n- Globex"

    assert render(RagAnswer(kind="all_companies", text=text)) == text
