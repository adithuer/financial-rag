"""Reading one value from one annual report: the core of step 23's tools.

Code searches inside the report, the LLM returns the value as printed with its
scale, currency, the fiscal year of its column and the source it comes from,
and code checks all it can: the value must be printed in that source with its
sign, the year must be the one asked for and printed there, and a scale other
than units must be stated there. A value that fails a check is unclear, never
found. The page is the cited source's, not one the LLM writes.

Only US number formats are read (numbers.py), so a value such as 1'234 is
unclear.
"""

import re
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.numbers import numbers_in, parse_number
from financial_rag.query.llm import NO_CALLS, Usage, usage_of
from financial_rag.query.prompts import LlmValue, Source, extract_messages
from financial_rag.query.rag import prompt_sources
from financial_rag.query.search import search

SCALES = {
    "units": Decimal(1),
    "thousands": Decimal(1_000),
    "millions": Decimal(1_000_000),
    "billions": Decimal(1_000_000_000),
}

EXTRACT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "value",
        "schema": LlmValue.model_json_schema(),
        "strict": True,
    },
}


@dataclass(frozen=True)
class Extracted:
    # found: passed every check. not_found: no source, or the LLM found none.
    # unclear: a value that failed a check; problem says which.
    status: Literal["found", "not_found", "unclear"]
    document_id: int
    # Signed, in whole units: the scale is applied.
    value: Decimal | None = None
    currency: str = ""
    # The cited source's first page.
    page: int | None = None
    # As the LLM copied it.
    printed: str | None = None
    problem: str | None = None
    # A measurement, so equal results stay equal whatever they cost.
    usage: Usage = field(default=NO_CALLS, compare=False)


async def extract_value(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    document_id: int,
    what: str,
    fiscal_year: int,
) -> Extracted:
    """The value `what` describes, such as "Total equity", for fiscal_year,
    read from the document and checked.

    Only the document is searched: the company's other documents are left
    out. `tei` and `reranker` have the two services' URLs as their base URLs.
    """
    company_id = await session.scalar(
        select(Document.company_id).where(Document.id == document_id)
    )
    if company_id is None:
        raise ValueError(f"document {document_id} has no company")
    others = await session.scalars(
        select(Document.id).where(
            Document.company_id == company_id, Document.id != document_id
        )
    )
    ranked = await search(
        session,
        tei,
        reranker,
        settings.retrieval,
        what,
        [company_id],
        excluded_documents=set(others),
    )
    sources = await prompt_sources(
        session, tei, settings.llm, ranked, f"{what}, fiscal year {fiscal_year}"
    )
    if not sources:
        return Extracted("not_found", document_id)
    reply = await model.bind(response_format=EXTRACT_FORMAT).ainvoke(
        extract_messages(sources, what, fiscal_year)
    )
    parsed = LlmValue.model_validate_json(reply.text)
    checked = check_value(parsed, sources, fiscal_year, document_id)
    return replace(checked, usage=usage_of([reply]))


def check_value(
    parsed: LlmValue, sources: list[Source], fiscal_year: int, document_id: int
) -> Extracted:
    """The LLM's reply as a result: found only if every check passes."""
    if not parsed.found:
        return Extracted("not_found", document_id)

    def unclear(problem: str) -> Extracted:
        return Extracted(
            "unclear", document_id, printed=parsed.printed, problem=problem
        )

    source = next((s for s in sources if s.id == parsed.source), None)
    if source is None:
        return unclear(f"cites source {parsed.source}, which it wasn't given")
    text = " ".join(source.text.split())
    printed = " ".join(parsed.printed.split())
    if not printed or not _printed_in(printed, text):
        return unclear("the value isn't printed in its source")
    number = parse_number(printed)
    if number is None or number.percent:
        return unclear("the value isn't one amount")
    if parsed.fiscal_year != fiscal_year:
        return unclear(f"the value is for fiscal year {parsed.fiscal_year}")
    if Decimal(fiscal_year) not in numbers_in(text):
        return unclear("the fiscal year isn't printed in the source")
    if not parsed.scale:
        return unclear("no scale")
    if parsed.scale != "units" and parsed.scale not in text.lower():
        return unclear(f"the scale {parsed.scale} isn't stated in the source")
    currency = parsed.currency.strip().upper()
    if not currency:
        return unclear("no currency")
    return Extracted(
        "found",
        document_id,
        value=number.value * SCALES[parsed.scale],
        currency=currency,
        page=source.page,
        printed=parsed.printed,
    )


def _printed_in(printed: str, text: str) -> bool:
    """Whether text prints exactly this, not as part of a longer number or
    word, and without a sign around it: 6,003 isn't printed in 16,003,
    6,003.5, (6,003) or -6,003."""
    pattern = rf"(?<![\w.,]){re.escape(printed)}(?![\w]|[.,][0-9])"
    for match in re.finditer(pattern, text):
        before = text[: match.start()].rstrip(" $")
        after = text[match.end() :].lstrip(" $%")
        if not before.endswith(("(", "-", "−")) and not after.startswith(")"):
            return True
    return False
