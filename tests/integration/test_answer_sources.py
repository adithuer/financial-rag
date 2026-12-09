"""Step 20's ways to give the LLM its sources, against a real Postgres with FakeTei."""

import math
from dataclasses import dataclass, replace

import pytest
from helpers import NEAR, FakeTei, add_company, in_transaction, new_document
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.evaluation.answers import (
    dataset_source,
    document_sources,
    search_sources,
)
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.query.prompts import Source, messages, source_block
from financial_rag.query.rag import TOKEN_FACTOR

pytestmark = pytest.mark.integration

QUESTION = "What was Acme's revenue in 2019?"
INTRO = "Acme sells anvils. Revenue was 5,829 in 2019."
HEADING = "Revenue table\n| | 2019 |\n| --- | --- |"
PART_1 = f"{HEADING}\n| Revenue | 5,829 |"
PART_2 = f"{HEADING}\n| Costs | 4,000 |"
TABLE = f"{PART_1}\n| Costs | 4,000 |"
ROW = "| Revenue | 5,829 |"
OTHER = "Acme revenue was 5,735 in 2018."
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


@dataclass(frozen=True)
class Reports:
    settings: Settings
    company: int
    # The question's PDF: text, a table in two parts and one of its rows.
    document: int
    # The company's other report.
    other: int
    # The question's PDF's text chunk, and its table's first part.
    intro: int
    table: int


def chunk(
    document_id: int,
    company_id: int,
    position: int,
    kind: str,
    text: str,
    page: int,
    table_index: int | None = None,
) -> Chunk:
    return Chunk(
        document_id=document_id,
        company_id=company_id,
        position=position,
        kind=kind,
        page=page,
        page_to=page,
        table_index=table_index,
        searchable=True,
        context="",
        text=text,
        embedding=NEAR,
    )


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        document = await new_document(session, acme, PROCESSED)
        other = await new_document(session, acme, PROCESSED)
        report = await session.get(Document, document)
        assert report is not None
        report.report_year = 2019
        intro = chunk(document, acme, 0, "text", INTRO, 1)
        table = chunk(document, acme, 1, "table", PART_1, 2, table_index=0)
        session.add_all(
            [
                intro,
                table,
                chunk(document, acme, 2, "table", PART_2, 3, table_index=0),
                chunk(document, acme, 3, "row", ROW, 2, table_index=0),
                chunk(other, acme, 0, "text", OTHER, 5),
            ]
        )
        await session.flush()
        return Reports(migrated, acme, document, other, intro.id, table.id)

    reports = in_transaction(migrated, add)
    settings = reports.settings.model_copy(update={"retrieval": RETRIEVAL})
    return replace(reports, settings=settings)


def parsed(reports: Reports, settings: Settings) -> tuple[list[Source], bool]:
    async def work(session: AsyncSession) -> tuple[list[Source], bool]:
        async with FakeTei().client() as tei:
            return await document_sources(
                session, tei, settings.llm, reports.document, QUESTION
            )

    return in_transaction(reports.settings, work)


def searched(reports: Reports, hidden: int | None) -> list[Source]:
    async def work(session: AsyncSession) -> list[Source]:
        async with FakeTei().client() as tei:
            return await search_sources(
                session, tei, tei, reports.settings, QUESTION, reports.company, hidden
            )

    return in_transaction(reports.settings, work)


def test_parsed_text_is_the_pdfs_chunks_in_order_with_whole_tables(
    reports: Reports,
) -> None:
    sources, complete = parsed(reports, reports.settings)

    assert complete
    assert sources == [
        Source(
            1, "Acme Corp", 2019, 1, 1, "text", INTRO, reports.document, reports.intro
        ),
        # Both parts as one table, pages 2-3, with its first part's chunk; its
        # row is left out.
        Source(
            2, "Acme Corp", 2019, 2, 3, "table", TABLE, reports.document, reports.table
        ),
    ]


def test_parsed_text_that_doesnt_fit_keeps_what_fits_and_says_so(
    reports: Reports,
) -> None:
    # FakeTei counts one token per word: room for the fixed part and the
    # text, not for the table.
    fixed = len("\n\n".join(m.text for m in messages([], QUESTION)).split())
    text = Source(
        1, "Acme Corp", 2019, 1, 1, "text", INTRO, reports.document, reports.intro
    )
    room = fixed + len(source_block(text).split())
    llm = reports.settings.llm.model_copy(
        update={
            "context_tokens": reports.settings.llm.answer_tokens
            + math.ceil(room * TOKEN_FACTOR)
        }
    )

    sources, complete = parsed(
        reports, reports.settings.model_copy(update={"llm": llm})
    )

    assert not complete
    assert sources == [text]


def test_the_dataset_text_gets_the_header_of_our_chunks(reports: Reports) -> None:
    async def work(session: AsyncSession) -> Source:
        return await dataset_source(session, reports.document, "The dataset's text")

    source = in_transaction(reports.settings, work)

    assert source == Source(
        1, "Acme Corp", 2019, 1, 3, "text", "The dataset's text", reports.document
    )


def test_search_finds_the_questions_pdf(reports: Reports) -> None:
    sources = searched(reports, hidden=None)

    found = [(s.text, s.document_id, s.chunk_id) for s in sources]
    assert (INTRO, reports.document, reports.intro) in found


def test_a_hidden_pdf_is_never_found_but_the_companys_other_pdf_is(
    reports: Reports,
) -> None:
    sources = searched(reports, hidden=reports.document)

    assert [source.text for source in sources] == [OTHER]
