"""check_each_company: a question about all companies, answered by reading each
company's annual report (step 23).

Needs no company_metrics: the LLM names the value in words, and code reads it
from each company's annual report for the fiscal year with query/extract.py,
one LLM call per company. Code sets the companies as for query_metrics, and
compares as query_metrics does. Each company is listed exactly once: match,
no match, unclear, other currency, not found or no report. A value not found
is never taken as zero.
"""

from dataclasses import dataclass
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.ingestion.metadata import ANNUAL
from financial_rag.query.extract import Extracted, extract_value
from financial_rag.query.llm import Usage, total_usage
from financial_rag.query.tools.metrics import (
    MILLION,
    WORDS,
    Limit,
    current_companies,
    matches,
    millions,
)
from financial_rag.query.tools.reading import Reading

Group = Literal[
    "match", "no_match", "unclear", "other_currency", "not_found", "no_report"
]
GROUPS: tuple[Group, ...] = (
    "match",
    "no_match",
    "unclear",
    "other_currency",
    "not_found",
    "no_report",
)


class CheckArguments(Limit):
    what: str = Field(
        min_length=1,
        max_length=200,
        description="The value in words, as a report names it, such as Total equity.",
    )


@dataclass(frozen=True)
class CompanyCheck:
    name: str
    group: Group
    # None for no report.
    extracted: Extracted | None = None
    document: str | None = None


@dataclass(frozen=True)
class CheckAnswer:
    arguments: CheckArguments
    # Every company once, by group in GROUPS' order, then by name.
    companies: list[CompanyCheck]
    # The extractions' LLM calls, which the agent's own replies don't hold.
    usage: Usage


async def check_each_company(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    arguments: CheckArguments,
    company_ids: tuple[int, ...] = (),
) -> CheckAnswer:
    """Every company with current documents, or of company_ids if any, its
    value read from its annual report for the year and compared."""
    rows = await session.execute(
        select(
            Document.company_id,
            func.coalesce(Document.title, Document.file_path),
            Document.id,
        ).where(
            Document.doc_type == ANNUAL,
            Document.status == PROCESSED,
            Document.report_year == arguments.fiscal_year,
        )
    )
    # At most one per company and year (the importer checks it).
    reports = {
        company_id: (title, document_id) for company_id, title, document_id in rows
    }
    checked = []
    usages = []
    for company_id, name in await current_companies(session, company_ids):
        if company_id not in reports:
            checked.append(CompanyCheck(name, "no_report"))
            continue
        title, document_id = reports[company_id]
        extracted = await extract_value(
            session,
            tei,
            reranker,
            model,
            settings,
            document_id,
            arguments.what,
            arguments.fiscal_year,
        )
        usages.append(extracted.usage)
        checked.append(
            CompanyCheck(name, _group(extracted, arguments), extracted, title)
        )
    checked.sort(key=lambda company: GROUPS.index(company.group))
    return CheckAnswer(arguments, checked, total_usage(usages))


def _group(extracted: Extracted, arguments: CheckArguments) -> Group:
    if extracted.status != "found" or extracted.value is None:
        return "unclear" if extracted.status == "unclear" else "not_found"
    limit = arguments.limit_millions * MILLION
    if extracted.currency != arguments.currency and limit != 0:
        return "other_currency"
    if matches(extracted.value, arguments.comparison, limit):
        return "match"
    return "no_match"


def render(answer: CheckAnswer) -> str:
    """The answer as the user sees it: what was read, then every company."""
    arguments = answer.arguments
    matching = sum(company.group == "match" for company in answer.companies)
    header = (
        f"{arguments.what}, fiscal year {arguments.fiscal_year}, "
        f"{WORDS[arguments.comparison]} "
        f"{millions(arguments.limit_millions * MILLION)} million "
        f"{arguments.currency}, read from each company's annual report: "
        f"{matching} of {len(answer.companies)} companies match."
    )
    headings = {
        "match": "Match",
        "no_match": "No match",
        "unclear": "Unclear: a value was read but failed a check",
        "other_currency": "Other currency, not compared",
        "not_found": "Not found in the annual report",
        "no_report": "No annual report for the year",
    }
    lines = [header]
    for group in GROUPS:
        members = [c for c in answer.companies if c.group == group]
        if not members:
            continue
        lines.append(f"{headings[group]} ({len(members)}):")
        lines += [f"- {company.name}{_details(company)}" for company in members]
    return "\n".join(lines)


def _details(company: CompanyCheck) -> str:
    extracted = company.extracted
    if extracted is None or extracted.status == "not_found":
        return ""
    if extracted.status == "unclear":
        return f": {extracted.printed} ({extracted.problem}; {company.document})"
    assert extracted.value is not None
    return (
        f": {millions(extracted.value)} million {extracted.currency} "
        f"({company.document}, page {extracted.page})"
    )


def check_companies_tool(
    reading: Reading, model: BaseChatModel, settings: Settings
) -> BaseTool:
    async def run(**arguments: object) -> str:
        async with reading.lock:
            answer = await check_each_company(
                reading.session,
                reading.tei,
                reading.reranker,
                model,
                settings,
                CheckArguments.model_validate(arguments),
                reading.company_ids,
            )
            reading.all_companies = answer
            return render(answer)

    return StructuredTool.from_function(
        coroutine=run,
        name="check_each_company",
        description=(
            "Compare all companies on a value read from each company's annual "
            "report, for values query_metrics doesn't have. Slower: reads one "
            "report per company. Lists every company: match, no match, unclear, "
            "other currency, not found or no report."
        ),
        args_schema=CheckArguments,
        # Its result is the answer: the agent stops after it.
        return_direct=True,
    )
