"""Reading one value from an annual report, against a real Postgres with FakeTei
and keyword search only, so a search finds exactly the chunks with its words."""

import asyncio
from dataclasses import dataclass
from decimal import Decimal

import pytest
from fake_llm import FakeModel
from helpers import FakeTei, add_company, add_document, in_transaction
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.extract import EXTRACT_FORMAT, Extracted, extract_value
from financial_rag.query.llm import Usage
from financial_rag.query.prompts import LlmValue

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
EQUITY_2022 = "Balance sheet in millions of USD, 2022: total equity (6,003)."
STAFF = "Acme had 120 staff in 2022."
EQUITY_2021 = "Balance sheet in millions of USD, 2021: total equity (4,601)."


@dataclass(frozen=True)
class Reports:
    settings: Settings
    # Acme's annual report for 2022, equity on page 47, and for 2021.
    report: int
    other: int


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    settings = migrated.model_copy(update={"retrieval": RETRIEVAL})

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        [equity, _] = await add_document(session, acme, [EQUITY_2022, STAFF])
        await session.execute(
            update(Chunk).where(Chunk.id == equity).values(page=47, page_to=47)
        )
        [other] = await add_document(session, acme, [EQUITY_2021])
        ids = await session.scalars(
            select(Chunk.document_id).where(Chunk.id.in_((equity, other)))
        )
        report, other_report = sorted(ids)
        return Reports(settings, report, other_report)

    return in_transaction(settings, add)


def reply(
    printed: str = "(6,003)",
    source: int | None = 1,
    found: bool = True,
) -> str:
    return LlmValue(
        found=found,
        source=source if found else None,
        printed=printed if found else "",
        scale="millions" if found else "",
        currency="USD" if found else "",
        fiscal_year=2022 if found else None,
    ).model_dump_json()


def extract(
    reports: Reports, *replies: str, what: str = "total equity"
) -> tuple[Extracted, FakeModel]:
    model = FakeModel(replies=list(replies))

    async def main() -> Extracted:
        engine = create_engine(reports.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await extract_value(
                    session,
                    tei,
                    tei,
                    model,
                    reports.settings,
                    reports.report,
                    what,
                    2022,
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def test_a_value_is_read_from_the_report_in_whole_units(reports: Reports) -> None:
    result, model = extract(reports, reply())

    assert result == Extracted(
        "found",
        reports.report,
        value=Decimal(-6_003_000_000),
        currency="USD",
        page=47,
        printed="(6,003)",
    )
    assert result.usage == Usage(1, 100, 10)
    assert model.options == [{"response_format": EXTRACT_FORMAT}]
    [prompt] = model.received
    assert prompt[-1].text.endswith("Value: total equity\nFiscal year: 2022")


def test_only_the_report_is_searched(reports: Reports) -> None:
    """The company's report for 2021 also has total equity, but isn't read."""
    _, model = extract(reports, reply())

    [prompt] = model.received
    assert EQUITY_2022 in prompt[-1].text
    assert EQUITY_2021 not in prompt[-1].text


def test_a_value_that_fails_its_check_is_unclear(reports: Reports) -> None:
    result, _ = extract(reports, reply("6,003"))

    assert (result.status, result.problem, result.value, result.page) == (
        "unclear",
        "the value isn't printed in its source",
        None,
        None,
    )
    assert result.usage == Usage(1, 100, 10)


def test_the_llms_not_found(reports: Reports) -> None:
    result, _ = extract(reports, reply(found=False))

    assert result == Extracted("not_found", reports.report)


def test_without_hits_the_llm_isnt_called(reports: Reports) -> None:
    result, model = extract(reports, what="goodwill")

    assert result == Extracted("not_found", reports.report)
    assert result.usage == Usage(0, 0, 0)
    assert model.received == []
