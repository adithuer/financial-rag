"""Reading one value with the language model from compose.yaml, against a real
Postgres, with FakeTei; run with pytest -m llm."""

import asyncio
from dataclasses import dataclass
from decimal import Decimal

import pytest
from helpers import FakeTei, add_company, add_document, in_transaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.metrics import METRICS
from financial_rag.query.extract import Extracted, extract_value
from financial_rag.query.llm import chat_model

# Not integration: CI runs those and has no model.
pytestmark = pytest.mark.llm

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
BALANCE_SHEET = (
    "Consolidated balance sheet\n"
    "In millions of USD\n"
    "| | December 31, 2022 | December 31, 2021 |\n"
    "| --- | --- | --- |\n"
    "| Total assets | 50,436 | 53,854 |\n"
    "| Total shareholders' equity (deficit) | (6,003) | (4,601) |\n"
    "| Total liabilities and shareholders' equity (deficit) | 50,436 | 53,854 |"
)


@dataclass(frozen=True)
class Report:
    settings: Settings
    document: int


@pytest.fixture
def report(migrated: Settings) -> Report:
    async def add(session: AsyncSession) -> Report:
        acme = await add_company(session, "Acme Corp")
        [chunk] = await add_document(session, acme, [BALANCE_SHEET])
        document = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == chunk)
        )
        assert document is not None
        return Report(migrated.model_copy(update={"retrieval": RETRIEVAL}), document)

    return in_transaction(migrated, add)


def extract(report: Report, what: str, fiscal_year: int) -> Extracted:
    async def main() -> Extracted:
        engine = create_engine(report.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await extract_value(
                    session,
                    tei,
                    tei,
                    chat_model(report.settings.llm),
                    report.settings,
                    report.document,
                    what,
                    fiscal_year,
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main())


def test_the_model_reads_a_negative_value_in_millions(report: Report) -> None:
    result = extract(report, METRICS["equity_parent"], 2022)

    assert (result.status, result.value, result.currency) == (
        "found",
        Decimal(-6_003_000_000),
        "USD",
    ), result.problem


def test_a_year_the_report_doesnt_show_is_never_found(report: Report) -> None:
    result = extract(report, METRICS["total_assets"], 2020)

    assert result.status != "found"
