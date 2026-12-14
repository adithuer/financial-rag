"""company_metrics from the annual reports: each metric read once (step 23).

Each current, processed annual report with a company and a year gets one
extraction per metric (query/extract.py). Values found are stored with their
report and page; values not found or unclear are counted and not stored.
Total equity follows the plan's rules: reported if found, otherwise
shareholders' equity plus non-controlling interests, otherwise shareholders'
equity alone, but only where the missing values were not found, never where
they were unclear.
"""

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal

import httpx
from langchain_core.language_models import BaseChatModel
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.config import Settings
from financial_rag.db.models import CompanyMetric, Document
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.ingestion.metadata import ANNUAL
from financial_rag.query.extract import Extracted, extract_value

logger = logging.getLogger(__name__)

# Each metric's description, which the search and the LLM get.
METRICS = {
    "equity_parent": "Total shareholders' equity attributable to the company",
    "equity_noncontrolling": "Noncontrolling interests in equity",
    "equity_total": "Total equity including noncontrolling interests",
    "net_income": "Net income attributable to the company",
    "total_assets": "Total assets",
}


def equity_total_row(
    total: Extracted,
    parent: Extracted,
    noncontrolling: Extracted,
    company_id: int,
    fiscal_year: int,
) -> CompanyMetric | None:
    """Total equity by the plan's rules, or None if they give none."""

    def row(
        source: Extracted, value: Decimal | None, method: str, page: int | None
    ) -> CompanyMetric:
        return CompanyMetric(
            metric="equity_total",
            fiscal_year=fiscal_year,
            company_id=company_id,
            value=value,
            unit=source.currency,
            method=method,
            document_id=source.document_id,
            page=page,
        )

    if total.status == "found":
        return row(total, total.value, "reported", total.page)
    if total.status != "not_found" or parent.status != "found":
        return None
    if noncontrolling.status == "found":
        if noncontrolling.currency != parent.currency:
            return None
        if parent.value is None or noncontrolling.value is None:
            return None
        return row(parent, parent.value + noncontrolling.value, "calculated", None)
    if noncontrolling.status == "not_found":
        return row(parent, parent.value, "parent", None)
    return None


@dataclass
class LoadResult:
    reports: int = 0
    llm_calls: int = 0
    # Metric -> status of its extractions -> how many.
    extracted: dict[str, Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    # Metric -> rows stored; for equity_total, by method too.
    stored: Counter[str] = field(default_factory=Counter)


async def load_metrics(
    sessions: async_sessionmaker[AsyncSession],
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    company_ids: tuple[int, ...] = (),
) -> LoadResult:
    """Read every metric from every annual report, or from those of
    company_ids if any, and replace the company's rows for the report's
    year; each report is committed on its own, so a run stopped halfway
    keeps the reports it finished."""
    query = select(Document.id, Document.company_id, Document.report_year).where(
        Document.doc_type == ANNUAL, Document.status == PROCESSED
    )
    if company_ids:
        query = query.where(Document.company_id.in_(company_ids))
    async with sessions() as session:
        selected = await session.execute(
            query.order_by(Document.company_id, Document.report_year)
        )
    # The metadata CSV gives every annual report a company and a year; the
    # check only tells the type checker.
    reports = [
        (document_id, company_id, year)
        for document_id, company_id, year in selected
        if company_id is not None and year is not None
    ]
    result = LoadResult()
    for document_id, company_id, year in reports:
        async with sessions.begin() as session:
            found: dict[str, Extracted] = {}
            for metric, what in METRICS.items():
                extracted = await extract_value(
                    session, tei, reranker, model, settings, document_id, what, year
                )
                found[metric] = extracted
                result.extracted[metric][extracted.status] += 1
                result.llm_calls += extracted.usage.calls
                if extracted.status == "unclear":
                    logger.info(
                        "Unclear %s in document %d: %s",
                        metric,
                        document_id,
                        extracted.problem,
                    )
            rows = [
                CompanyMetric(
                    metric=metric,
                    fiscal_year=year,
                    company_id=company_id,
                    value=extracted.value,
                    unit=extracted.currency,
                    method="reported",
                    document_id=document_id,
                    page=extracted.page,
                )
                for metric, extracted in found.items()
                if metric != "equity_total" and extracted.status == "found"
            ]
            total = equity_total_row(
                found["equity_total"],
                found["equity_parent"],
                found["equity_noncontrolling"],
                company_id,
                year,
            )
            if total is not None:
                rows.append(total)
            await session.execute(
                delete(CompanyMetric).where(
                    CompanyMetric.company_id == company_id,
                    CompanyMetric.fiscal_year == year,
                )
            )
            session.add_all(rows)
            for stored in rows:
                result.stored[stored.metric] += 1
                if stored.metric == "equity_total":
                    result.stored[f"equity_total {stored.method}"] += 1
        result.reports += 1
    return result
