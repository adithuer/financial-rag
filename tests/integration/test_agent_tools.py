"""The agent's search and open_page against a real Postgres, with FakeTei."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import pytest
from helpers import FakeTei, add_company, add_document, in_transaction
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.tools import make_tools
from financial_rag.query.tools.open_page import NO_PAGE
from financial_rag.query.tools.reading import TOOL_TOKENS, Reading
from financial_rag.query.tools.search import NOTHING_FOUND

pytestmark = pytest.mark.integration

RETRIEVAL = RetrievalSettings(
    candidates=50,
    rrf_k=60,
    results=10,
    searches=["keyword", "vector"],
    keyword_ranking="bm25",
    names_removed_from=["keyword"],
    whole_tables=True,
    table_tokens=3072,
    reranker=False,
    rerank_candidates=20,
)
ACME = ["Acme revenue was 5,829 in 2019.", "Acme staff grew to 120 in 2019."]
GLOBEX = "Globex revenue was 9,999 in 2019."


@dataclass(frozen=True)
class Reports:
    settings: Settings
    acme: int
    globex: int
    # Document ids.
    acme_report: int
    globex_report: int


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    """Acme's report, its second chunk on page 2, and Globex's report."""

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        [_, second] = await add_document(session, acme, ACME)
        await session.execute(
            update(Chunk).where(Chunk.id == second).values(page=2, page_to=2)
        )
        globex = await add_company(session, "Globex")
        [globex_chunk] = await add_document(session, globex, [GLOBEX])
        acme_report = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == second)
        )
        globex_report = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == globex_chunk)
        )
        assert acme_report is not None and globex_report is not None
        return Reports(migrated, acme, globex, acme_report, globex_report)

    return in_transaction(migrated, add)


def use_tools[T](
    reports: Reports,
    company_ids: tuple[int, ...],
    work: Callable[[Callable[..., Awaitable[str]], Reading], Awaitable[T]],
) -> T:
    """work gets a function that runs a tool by name, and the reading."""

    async def main() -> T:
        engine = create_engine(reports.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                reading = Reading(
                    session, tei, tei, RETRIEVAL, company_ids, "Acme's revenue?"
                )
                tools = {tool.name: tool for tool in make_tools(reading)}

                async def run(name: str, **args: object) -> str:
                    result = await tools[name].ainvoke(args)
                    assert isinstance(result, str)
                    return result

                return await work(run, reading)
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main())


def test_search_reaches_only_the_allowed_company(reports: Reports) -> None:
    async def work(run: Callable[..., Awaitable[str]], _: Reading) -> str:
        return await run("search", query="Globex revenue 9,999")

    result = use_tools(reports, (reports.acme,), work)

    assert all(text in result for text in ACME)
    assert "Globex" not in result
    assert f'document="{reports.acme_report}"' in result


def test_search_without_a_company_reaches_all_documents(reports: Reports) -> None:
    async def work(run: Callable[..., Awaitable[str]], _: Reading) -> str:
        return await run("search", query="revenue")

    result = use_tools(reports, (), work)

    assert GLOBEX in result
    assert ACME[0] in result


def test_open_page_reads_a_page_of_an_allowed_document(reports: Reports) -> None:
    async def work(run: Callable[..., Awaitable[str]], _: Reading) -> str:
        return await run("open_page", document=reports.acme_report, page=2)

    result = use_tools(reports, (reports.acme,), work)

    assert ACME[1] in result
    assert ACME[0] not in result
    assert 'pages="2"' in result


def test_open_page_gives_the_same_answer_for_another_company_and_no_such_page(
    reports: Reports,
) -> None:
    async def work(run: Callable[..., Awaitable[str]], _: Reading) -> list[str]:
        return [
            await run("open_page", document=reports.globex_report, page=1),
            await run("open_page", document=reports.acme_report, page=9),
            await run("open_page", document=reports.globex_report + 100, page=1),
        ]

    assert use_tools(reports, (reports.acme,), work) == [NO_PAGE] * 3


def test_a_source_read_again_keeps_its_id(reports: Reports) -> None:
    async def work(run: Callable[..., Awaitable[str]], reading: Reading) -> str:
        await run("search", query="revenue")
        page = await run("open_page", document=reports.acme_report, page=2)
        await run("search", query="staff")
        assert len(reading.sources) == 2
        return page

    page = use_tools(reports, (reports.acme,), work)

    # Search read both chunks first, staff as source 2.
    assert '<source id="2"' in page


def test_a_calculation_may_use_a_number_a_search_returned(reports: Reports) -> None:
    async def work(run: Callable[..., Awaitable[str]], _: Reading) -> list[str]:
        before = await run("calculate", formula="5829 - 120")
        await run("search", query="revenue")
        return [before, await run("calculate", formula="5829 - 120")]

    before, after = use_tools(reports, (reports.acme,), work)

    assert before.startswith("numbers not printed")
    assert after == "5709"


def test_a_source_longer_than_the_budget_is_left_out(migrated: Settings) -> None:
    # FakeTei counts one token per word.
    long = " ".join(["revenue"] * TOOL_TOKENS)

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        await add_document(session, acme, [long])
        return Reports(migrated, acme, 0, 0, 0)

    reports = in_transaction(migrated, add)

    async def work(run: Callable[..., Awaitable[str]], reading: Reading) -> str:
        result = await run("search", query="revenue")
        assert reading.sources == []
        return result

    assert use_tools(reports, (reports.acme,), work) == NOTHING_FOUND
