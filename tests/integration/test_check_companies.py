"""check_each_company against a real Postgres, with FakeTei, keyword search only
and a fake model that answers each company in turn, by name."""

import asyncio
from typing import Any

import pytest
from fake_llm import FakeModel
from helpers import FakeTei, add_company, add_document, in_transaction
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Company, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.llm import Usage
from financial_rag.query.prompts import LlmValue
from financial_rag.query.tools.check_companies import (
    CheckAnswer,
    CheckArguments,
    check_companies_tool,
    check_each_company,
    render,
)
from financial_rag.query.tools.reading import Reading

pytestmark = pytest.mark.integration

RETRIEVAL = RetrievalSettings(
    candidates=50,
    rrf_k=60,
    results=10,
    searches=["keyword"],
    keyword_ranking="bm25",
    names_removed_from=["keyword"],
    whole_tables=True,
    table_tokens=3072,
    reranker=False,
    rerank_candidates=20,
)
# Company -> (year of its annual report, its text).
REPORTS = {
    "Acme Corp": (2022, "Acme in millions of USD, 2022: total equity (6,003)."),
    "Globex": (2022, "Globex in millions of USD, 2022: total equity 8,735."),
    "Hooli": (2022, "Hooli in millions of USD, 2022: total equity 120."),
    "Initech": (2022, "Initech in millions of USD, 2022: total equity is shown later."),
    "Rigiblick AG": (2022, "Rigiblick in millions of CHF, 2022: total equity (10)."),
    "Umbrella": (2021, "Umbrella in millions of USD, 2021: total equity 50."),
}


def found(printed: str, currency: str = "USD") -> str:
    return LlmValue(
        found=True,
        source=1,
        printed=printed,
        scale="millions",
        currency=currency,
        fiscal_year=2022,
    ).model_dump_json()


NOT_FOUND = LlmValue(
    found=False, source=None, printed="", scale="", currency="", fiscal_year=None
).model_dump_json()
# By company name; Umbrella has no report for 2022 and isn't asked. Hooli's
# 99 isn't printed in its report.
REPLIES = [
    found("(6,003)"),
    found("8,735"),
    found("99"),
    NOT_FOUND,
    found("(10)", "CHF"),
]


@pytest.fixture
def stored(migrated: Settings) -> Settings:
    settings = migrated.model_copy(update={"retrieval": RETRIEVAL})

    async def add(session: AsyncSession) -> None:
        for name, (year, text) in REPORTS.items():
            company = await add_company(session, name)
            [chunk] = await add_document(session, company, [text])
            document = await session.scalar(
                select(Chunk.document_id).where(Chunk.id == chunk)
            )
            await session.execute(
                update(Document)
                .where(Document.id == document)
                .values(
                    doc_type="annual", report_year=year, title=f"{name} report {year}"
                )
            )

    in_transaction(settings, add)
    return settings


def arguments(**changed: Any) -> CheckArguments:
    return CheckArguments.model_validate(
        {
            "what": "Total equity",
            "fiscal_year": 2022,
            "comparison": "<",
            "limit_millions": 0,
        }
        | changed
    )


def check(
    settings: Settings, query: CheckArguments, replies: list[str] = REPLIES
) -> tuple[CheckAnswer, FakeModel]:
    model = FakeModel(replies=list(replies))

    async def main() -> CheckAnswer:
        engine = create_engine(settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await check_each_company(
                    session, tei, tei, model, settings, query
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def groups(answer: CheckAnswer) -> dict[str, str]:
    return {company.name: company.group for company in answer.companies}


def test_every_company_is_listed_once_in_its_group(stored: Settings) -> None:
    answer, _ = check(stored, arguments())

    assert groups(answer) == {
        "Acme Corp": "match",
        # A sign compares across currencies.
        "Rigiblick AG": "match",
        "Globex": "no_match",
        "Hooli": "unclear",
        "Initech": "not_found",
        "Umbrella": "no_report",
    }
    assert [company.group for company in answer.companies] == [
        "match",
        "match",
        "no_match",
        "unclear",
        "not_found",
        "no_report",
    ]


def test_a_value_not_found_is_never_zero(stored: Settings) -> None:
    answer, _ = check(stored, arguments(comparison=">", limit_millions=-1))

    assert groups(answer)["Initech"] == "not_found"
    assert groups(answer)["Umbrella"] == "no_report"


def test_one_llm_call_per_company_with_a_report_reading_only_its_report(
    stored: Settings,
) -> None:
    answer, model = check(stored, arguments())

    assert answer.usage == Usage(5, 500, 50)
    assert len(model.received) == 5
    for (name, (_, text)), prompt in zip(REPORTS.items(), model.received, strict=False):
        assert text in prompt[-1].text
        others = [t for n, (_, t) in REPORTS.items() if n != name]
        assert not any(other in prompt[-1].text for other in others)


def test_another_currency_isnt_compared_with_a_limit(stored: Settings) -> None:
    answer, _ = check(stored, arguments(limit_millions=1_000))

    assert groups(answer)["Rigiblick AG"] == "other_currency"


def test_the_answer_says_where_each_value_was_read(stored: Settings) -> None:
    answer, _ = check(stored, arguments())

    lines = render(answer).splitlines()
    assert lines[0] == (
        "Total equity, fiscal year 2022, below 0 million USD, read from each "
        "company's annual report: 2 of 6 companies match."
    )
    assert "- Acme Corp: -6,003 million USD (Acme Corp report 2022, page 1)" in lines
    assert (
        "- Hooli: 99 (the value isn't printed in its source; Hooli report 2022)"
        in lines
    )
    assert "Not found in the annual report (1):" in lines
    assert "- Initech" in lines
    assert "No annual report for the year (1):" in lines
    assert "- Umbrella" in lines


@pytest.mark.parametrize(
    "changed",
    [
        {"what": ""},
        {"what": "x" * 201},
        {"fiscal_year": 1800},
        {"comparison": "=="},
        {"company": "Acme Corp"},
    ],
    ids=["empty", "too long", "year", "comparison", "extra"],
)
def test_wrong_arguments_are_rejected(changed: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        arguments(**changed)


def test_the_tool_returns_the_rendered_answer(stored: Settings) -> None:
    model = FakeModel(replies=list(REPLIES))

    async def main() -> Any:
        engine = create_engine(stored)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                reading = Reading(session, tei, tei, stored.retrieval, (), "")
                tool = check_companies_tool(reading, model, stored)
                return await tool.ainvoke(
                    {
                        "what": "Total equity",
                        "fiscal_year": 2022,
                        "comparison": "<",
                        "limit_millions": 0,
                    }
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    assert asyncio.run(main()) == render(check(stored, arguments())[0])


def test_a_company_list_reads_only_its_companies(stored: Settings) -> None:
    model = FakeModel(replies=list(REPLIES[:1]))

    async def main() -> Any:
        engine = create_engine(stored)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                ids = await session.scalars(
                    select(Company.id).where(
                        Company.name.in_(["Acme Corp", "Umbrella"])
                    )
                )
                reading = Reading(session, tei, tei, stored.retrieval, tuple(ids), "")
                await check_companies_tool(reading, model, stored).ainvoke(
                    {
                        "what": "Total equity",
                        "fiscal_year": 2022,
                        "comparison": "<",
                        "limit_millions": 0,
                    }
                )
                return reading.all_companies
        finally:
            await tei.aclose()
            await engine.dispose()

    answer = asyncio.run(main())
    assert groups(answer) == {"Acme Corp": "match", "Umbrella": "no_report"}
    assert len(model.received) == 1
