"""metrics load against a real Postgres, with FakeTei, keyword search only and a
fake model that answers each extraction in METRICS order."""

import asyncio
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from fake_llm import FakeModel
from helpers import FakeTei, add_company, add_document, in_transaction
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, CompanyMetric, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.documents import REGISTERED
from financial_rag.ingestion.metrics import METRICS, LoadResult, load_metrics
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
# Every metric's search finds this chunk, so each one asks the model.
ACME = (
    "Balance sheet in millions of USD, 2022: total shareholders' equity (6,010); "
    "noncontrolling interests 7; total equity (6,003); net income 6,177; "
    "total assets 50,436."
)
GLOBEX = (
    "Balance sheet in millions of USD, 2022: total shareholders' equity 8,735; "
    "net income attributable 1,200; total assets 61,000."
)


@dataclass(frozen=True)
class Reports:
    settings: Settings
    acme: int
    globex: int
    # Acme's and Globex's annual reports for 2022.
    acme_report: int
    globex_report: int


async def report(
    session: AsyncSession,
    company_id: int,
    text: str,
    doc_type: str | None = "annual",
    status: str | None = None,
) -> int:
    [chunk] = await add_document(session, company_id, [text])
    await session.execute(update(Chunk).where(Chunk.id == chunk).values(page=12))
    document_id = await session.scalar(
        select(Chunk.document_id).where(Chunk.id == chunk)
    )
    assert document_id is not None
    values: dict[str, Any] = {"doc_type": doc_type, "report_year": 2022}
    if status:
        values["status"] = status
    await session.execute(
        update(Document).where(Document.id == document_id).values(**values)
    )
    return document_id


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    settings = migrated.model_copy(update={"retrieval": RETRIEVAL})

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        acme_report = await report(session, acme, ACME)
        # Never read: a quarterly report, and an annual report not processed.
        await report(session, acme, ACME, doc_type="10q")
        await report(session, acme, ACME, status=REGISTERED)
        globex = await add_company(session, "Globex")
        globex_report = await report(session, globex, GLOBEX)
        return Reports(settings, acme, globex, acme_report, globex_report)

    return in_transaction(settings, add)


def found(printed: str) -> str:
    return LlmValue(
        found=True,
        source=1,
        printed=printed,
        scale="millions",
        currency="USD",
        fiscal_year=2022,
    ).model_dump_json()


NOT_FOUND = LlmValue(
    found=False, source=None, printed="", scale="", currency="", fiscal_year=None
).model_dump_json()
# In METRICS order: equity_parent, equity_noncontrolling, equity_total,
# net_income, total_assets. Acme's total assets aren't printed as copied.
ACME_REPLIES = [found("(6,010)"), found("7"), found("(6,003)"), found("6,177")]
ACME_REPLIES.append(found("50,437"))
GLOBEX_REPLIES = [found("8,735"), NOT_FOUND, NOT_FOUND, found("1,200")]
GLOBEX_REPLIES.append(found("61,000"))


def load(
    reports: Reports, replies: list[str], company_ids: tuple[int, ...] = ()
) -> tuple[LoadResult, FakeModel]:
    model = FakeModel(replies=list(replies))

    async def main() -> LoadResult:
        engine = create_engine(reports.settings)
        tei = FakeTei().client()
        try:
            return await load_metrics(
                create_sessionmaker(engine),
                tei,
                tei,
                model,
                reports.settings,
                company_ids,
            )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def stored(settings: Settings) -> dict[tuple[int, str], tuple[Any, ...]]:
    async def read(session: AsyncSession) -> Any:
        rows = await session.scalars(select(CompanyMetric))
        return {
            (row.company_id, row.metric): (
                row.fiscal_year,
                row.value,
                row.unit,
                row.method,
                row.document_id,
                row.page,
            )
            for row in rows
        }

    return in_transaction(settings, read)


def million(value: int) -> Decimal:
    return Decimal(value) * 1_000_000


def test_each_annual_report_fills_its_companys_metrics(reports: Reports) -> None:
    result, model = load(reports, ACME_REPLIES + GLOBEX_REPLIES)

    acme, globex = reports.acme_report, reports.globex_report
    assert stored(reports.settings) == {
        (reports.acme, "equity_parent"): (
            2022, million(-6_010), "USD", "reported", acme, 12
        ),
        (reports.acme, "equity_noncontrolling"): (
            2022, million(7), "USD", "reported", acme, 12
        ),
        (reports.acme, "equity_total"): (
            2022, million(-6_003), "USD", "reported", acme, 12
        ),
        (reports.acme, "net_income"): (2022, million(6_177), "USD", "reported", acme, 12),
        (reports.globex, "equity_parent"): (
            2022, million(8_735), "USD", "reported", globex, 12
        ),
        (reports.globex, "equity_total"): (
            2022, million(8_735), "USD", "parent", globex, None
        ),
        (reports.globex, "net_income"): (
            2022, million(1_200), "USD", "reported", globex, 12
        ),
        (reports.globex, "total_assets"): (
            2022, million(61_000), "USD", "reported", globex, 12
        ),
    }  # fmt: skip
    # Two reports with five extractions each; the others weren't read.
    assert (result.reports, result.llm_calls, len(model.received)) == (2, 10, 10)
    assert result.extracted["total_assets"] == {"found": 1, "unclear": 1}
    assert result.extracted["equity_total"] == {"found": 1, "not_found": 1}
    assert result.stored["equity_total"] == 2
    assert result.stored["equity_total parent"] == 1
    assert result.stored["total_assets"] == 1
    for metric, prompt in zip(METRICS.values(), model.received[:5], strict=True):
        assert prompt[-1].text.endswith(f"Value: {metric}\nFiscal year: 2022")


def test_loading_again_replaces_the_companys_values(reports: Reports) -> None:
    async def earlier(session: AsyncSession) -> None:
        for year in (2022, 2021):
            session.add(
                CompanyMetric(
                    metric="total_assets",
                    fiscal_year=year,
                    company_id=reports.acme,
                    value=Decimal(1),
                    unit="USD",
                    method="reported",
                    document_id=reports.acme_report,
                    page=1,
                )
            )

    in_transaction(reports.settings, earlier)

    load(reports, ACME_REPLIES + GLOBEX_REPLIES)

    async def years(session: AsyncSession) -> Any:
        return list(
            await session.scalars(
                select(CompanyMetric.fiscal_year).where(
                    CompanyMetric.company_id == reports.acme,
                    CompanyMetric.metric == "total_assets",
                )
            )
        )

    # Acme's total assets for 2022 are unclear now, so its old value is gone;
    # 2021 had no report in this load and stays.
    assert in_transaction(reports.settings, years) == [2021]
    assert stored(reports.settings)[reports.acme, "equity_total"][1] == million(-6_003)


def test_a_finished_report_stays_when_a_later_one_fails(reports: Reports) -> None:
    # The model has no replies left for Globex.
    with pytest.raises(IndexError):
        load(reports, ACME_REPLIES)

    companies = {company for company, _ in stored(reports.settings)}
    assert companies == {reports.acme}


def test_a_company_list_reads_only_its_companies(reports: Reports) -> None:
    result, model = load(reports, GLOBEX_REPLIES, (reports.globex,))

    assert (result.reports, len(model.received)) == (1, 5)
    assert {company for company, _ in stored(reports.settings)} == {reports.globex}
