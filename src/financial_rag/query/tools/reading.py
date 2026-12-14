"""What the tools of one question share: their scope and what they have read.

Every source a tool returns gets an id the answer cites; a source read again
keeps its id. Each result is cut to TOOL_TOKENS, counted by TEI as fixed RAG
counts its prompt.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings
from financial_rag.db.models import Company, Document
from financial_rag.numbers import numbers_in
from financial_rag.query.prompts import Source, source_block
from financial_rag.query.rag import TOKEN_FACTOR, fit_sources
from financial_rag.query.search import Hit
from financial_rag.tei import count_tokens

if TYPE_CHECKING:
    from financial_rag.query.tools.check_companies import CheckAnswer
    from financial_rag.query.tools.metrics import MetricsAnswer

# The most tokens of the LLM one tool result may take: a quarter of the 8,192
# of its context, so a few results fit next to the rules (decisions.md).
TOOL_TOKENS = 2048


@dataclass
class Reading:
    """What the tools of one question share: their scope, set by code, and what
    the agent has read and calculated so far.

    company_ids: the companies the tools may reach; empty for all documents.
    """

    session: AsyncSession
    tei: httpx.AsyncClient
    reranker: httpx.AsyncClient
    settings: RetrievalSettings
    company_ids: tuple[int, ...]
    question: str
    sources: list[Source] = field(default_factory=list)
    # Each calculate result, unrounded.
    calculated: list[Decimal] = field(default_factory=list)
    # The numbers of each result as calculate shows it.
    shown: set[Decimal] = field(default_factory=set)
    # The agent may call several tools at once; the session serves one at a time.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # The result of query_metrics or check_each_company, which is the answer.
    all_companies: "MetricsAnswer | CheckAnswer | None" = None

    def printed(self) -> set[Decimal]:
        """The numbers a formula may use: the question's, those of every
        source read and those of each result shown."""
        return numbers_in(self.question).union(
            self.shown, *(numbers_in(source.text) for source in self.sources)
        )

    async def read(self, ranked: Sequence[Sequence[Hit]]) -> list[Source]:
        """The hits that fit TOOL_TOKENS as sources, taken in turns as fixed
        RAG takes them; new ones are added to the sources read."""
        hits = [hit for hits in ranked for hit in hits]
        if not hits:
            return []
        documents = await _documents(self.session, {hit.document_id for hit in hits})
        blocks = [
            source_block(_source(hit, 0, documents), document=True) for hit in hits
        ]
        counts = dict(
            zip(
                (hit.chunk_id for hit in hits),
                await count_tokens(self.tei, blocks),
                strict=True,
            )
        )
        chosen = fit_sources(
            [[(hit, counts[hit.chunk_id]) for hit in hits] for hits in ranked],
            int(TOOL_TOKENS / TOKEN_FACTOR),
        )
        return [self._known(hit, documents) for hit in chosen]

    def _known(
        self, hit: Hit, documents: dict[int, tuple[str | None, int | None]]
    ) -> Source:
        """The source read before with the same document and text, or a new one."""
        for source in self.sources:
            if (source.document_id, source.text) == (hit.document_id, hit.text):
                return source
        source = _source(hit, len(self.sources) + 1, documents)
        self.sources.append(source)
        return source


def show(sources: Sequence[Source]) -> str:
    """Sources as a tool result shows them, with their document ids."""
    return "\n\n".join(source_block(source, document=True) for source in sources)


async def _documents(
    session: AsyncSession, document_ids: set[int]
) -> dict[int, tuple[str | None, int | None]]:
    """Document id -> its company's name and report year."""
    rows = await session.execute(
        select(Document.id, Company.name, Document.report_year)
        .outerjoin(Company, Company.id == Document.company_id)
        .where(Document.id.in_(document_ids))
    )
    return {id: (name, year) for id, name, year in rows}


def _source(
    hit: Hit, id: int, documents: dict[int, tuple[str | None, int | None]]
) -> Source:
    company, report_year = documents[hit.document_id]
    return Source(
        id,
        company,
        report_year,
        hit.page,
        hit.page_to,
        hit.kind,
        hit.text,
        hit.document_id,
        hit.chunk_id,
        hit.score,
    )
