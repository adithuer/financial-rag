"""A retrieval run on hand-made chunks in a real Postgres, with FakeTei."""

from typing import Any

import pytest
from helpers import NEAR, FakeTei, add_company, add_document, in_transaction
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import ChunkingSettings, RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.evaluation.benchmarks import EvidencePage, Question, TableRow
from financial_rag.evaluation.retrieval import (
    CompanyFilter,
    QuestionResult,
    check_index,
    document_statuses,
    evaluate_run,
)
from financial_rag.ingestion.documents import FAILED, REGISTERED

pytestmark = pytest.mark.integration

HYBRID = RetrievalSettings(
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
# Keyword search alone, so the ranks follow BM25 only.
KEYWORD = HYBRID.model_copy(update={"searches": ["keyword"]})


async def pdf_of(session: AsyncSession, chunk_id: int) -> str:
    """The SHA-256 of the chunk's document, as a question names its PDF."""
    sha256 = await session.scalar(
        select(Document.sha256)
        .join(Chunk, Chunk.document_id == Document.id)
        .where(Chunk.id == chunk_id)
    )
    assert sha256 is not None
    return sha256


def question(
    text: str, pdf: str, evidence: tuple[Any, ...] = (), id_: str = "q1"
) -> Question:
    return Question(
        id=id_,
        dataset="finqa",
        split="dev",
        question=text,
        answer="1",
        pdf="x.pdf",
        pdf_sha256=pdf,
        company="As the dataset writes it",
        evidence=evidence,
    )


def run(
    settings: Settings,
    questions: list[Question],
    company_filter: CompanyFilter = "correct",
    retrieval: RetrievalSettings = KEYWORD,
    tei: FakeTei | None = None,
) -> list[QuestionResult]:
    async def work(session: AsyncSession) -> list[QuestionResult]:
        # One fake stands in for both services.
        async with (tei or FakeTei()).client() as client:
            return await evaluate_run(
                session, client, client, retrieval, company_filter, questions
            )

    return in_transaction(settings, work)


def test_a_run_records_the_rank_and_what_each_hit_holds(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, str]:
        company = await add_company(session, "Alpha")
        # Another document of the company ranks first.
        await add_document(session, company, ["revenue growth revenue growth"])
        [right] = await add_document(session, company, ["| Revenue | 120 | 100 |"])
        return company, await pdf_of(session, right)

    company, pdf = in_transaction(migrated, add)
    evidence = (
        TableRow(row=1, cells=("revenue", "120", "100")),
        EvidencePage(page=1, text="Revenue 120"),
        EvidencePage(page=2, text="Revenue 100"),
        EvidencePage(page=1, text="the same page twice"),
    )

    [result] = run(migrated, [question("What was the revenue growth?", pdf, evidence)])

    assert result.rank == 2
    assert (result.company, result.company_ids, result.lookup) == (
        "As the dataset writes it",
        (company,),
        None,
    )
    assert (result.labelled_rows, result.evidence_pages) == (1, (1, 2))
    assert result.seconds > 0
    other, right = result.hits
    # FakeTei counts one token per word.
    assert (other.correct, other.tokens, other.rows, other.pages) == (False, 4, (), ())
    assert (right.correct, right.tokens, right.rows, right.pages) == (
        True,
        7,
        (0,),
        (1,),
    )
    assert (right.kind, right.page, right.page_to) == ("text", 1, 1)


def test_without_a_hit_from_the_pdf_there_is_no_rank(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> str:
        company = await add_company(session, "Alpha")
        await add_document(session, company, ["revenue growth"])
        [right] = await add_document(session, company, ["board of directors"])
        return await pdf_of(session, right)

    pdf = in_transaction(migrated, add)

    [result] = run(migrated, [question("What was the revenue growth?", pdf)])

    assert result.rank is None
    assert [hit.correct for hit in result.hits] == [False]


@pytest.mark.parametrize(
    ("company_filter", "text", "searched", "lookup"),
    [
        ("correct", "What was Visa's revenue?", ["visa"], None),
        ("none", "What was Visa's revenue?", [], None),
        ("found", "What was Visa's revenue?", ["visa"], "found"),
        # No company in the question: all companies, as the system does.
        ("found", "What was the revenue?", [], "none"),
    ],
)
def test_each_company_filter(
    migrated: Settings,
    company_filter: CompanyFilter,
    text: str,
    searched: list[str],
    lookup: str | None,
) -> None:
    async def add(session: AsyncSession) -> tuple[dict[str, int], str]:
        visa = await add_company(session, "Visa Inc.")
        amex = await add_company(session, "American Express")
        [right] = await add_document(session, visa, ["revenue"])
        await add_document(session, amex, ["revenue"])
        return {"visa": visa, "amex": amex}, await pdf_of(session, right)

    companies, pdf = in_transaction(migrated, add)

    [result] = run(migrated, [question(text, pdf)], company_filter)

    assert result.company_ids == tuple(companies[name] for name in searched)
    assert result.lookup == lookup
    # One hit per company searched; all companies have one each.
    assert len(result.hits) == (len(searched) or len(companies))


def test_several_found_companies_are_merged_by_score(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[set[int], str]:
        visa = await add_company(session, "Visa Inc.")
        amex = await add_company(session, "American Express")
        [right, _] = await add_document(
            session, visa, ["revenue revenue growth", "revenue"]
        )
        await add_document(session, amex, ["revenue"])
        return {visa, amex}, await pdf_of(session, right)

    companies, pdf = in_transaction(migrated, add)
    two = KEYWORD.model_copy(update={"results": 2})

    [result] = run(
        migrated,
        [question("Revenue of Visa and American Express?", pdf)],
        "found",
        two,
    )

    assert set(result.company_ids) == companies
    # Each company's first chunk has the best score, 1 / 61; Visa's second
    # (1 / 62) loses its place.
    assert [hit.correct for hit in result.hits] == [True, False]


def test_only_the_first_question_is_searched_once_more_untimed(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> str:
        company = await add_company(session, "Alpha")
        [right] = await add_document(session, company, ["revenue"], vector=NEAR)
        return await pdf_of(session, right)

    pdf = in_transaction(migrated, add)
    tei = FakeTei()
    questions = [
        question("first revenue", pdf, id_="q1"),
        question("second revenue", pdf, id_="q2"),
    ]

    results = run(migrated, questions, retrieval=HYBRID, tei=tei)

    assert [r.rank for r in results] == [1, 1]
    assert tei.embedded == [["first revenue"], ["first revenue"], ["second revenue"]]


def test_a_question_without_its_document_stops_the_run_before_searching(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> str:
        company = await add_company(session, "Alpha")
        [chunk] = await add_document(session, company, ["revenue"])
        return await pdf_of(session, chunk)

    pdf = in_transaction(migrated, add)
    tei = FakeTei()
    questions = [question("revenue", pdf), question("revenue", "0" * 64, id_="q2")]

    with pytest.raises(ValueError, match="1 of 2 questions have no document.*q2"):
        run(migrated, questions, retrieval=HYBRID, tei=tei)

    assert tei.embedded == []


WHOLE = ChunkingSettings(text_tokens=512, max_tokens=1024, tables="whole", context=[])
ROWS = WHOLE.model_copy(update={"tables": "rows"})
COMPANY = WHOLE.model_copy(update={"context": ["company"]})


@pytest.mark.parametrize(
    ("chunks", "chunking", "problem"),
    [
        ("none", WHOLE, "no processed documents"),
        ("text", WHOLE, None),
        ("row", WHOLE, "1 row chunks with chunking.tables whole"),
        ("text", ROWS, "0 row chunks with chunking.tables rows"),
        ("row", ROWS, None),
        ("text", COMPANY, r"0 chunks with context lines .*\['company'\]"),
        ("context", WHOLE, r"1 chunks with context lines .*\[\]"),
        ("context", COMPANY, None),
    ],
)
def test_check_index_needs_processed_documents_chunked_as_configured(
    migrated: Settings,
    chunks: str,
    chunking: ChunkingSettings,
    problem: str | None,
) -> None:
    async def add(session: AsyncSession) -> None:
        if chunks == "none":
            return
        company = await add_company(session, "Alpha")
        [chunk] = await add_document(session, company, ["revenue"])
        changes = {"kind": "row"} if chunks == "row" else {}
        if chunks == "context":
            changes = {"context": "Company: Alpha"}
        if changes:
            await session.execute(
                update(Chunk).where(Chunk.id == chunk).values(**changes)
            )

    in_transaction(migrated, add)

    def check() -> None:
        in_transaction(migrated, lambda session: check_index(session, chunking))

    if problem is None:
        check()
    else:
        with pytest.raises(ValueError, match=problem):
            check()


def test_document_statuses_counts_the_documents_by_status(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> dict[str, int]:
        company = await add_company(session, "Alpha")
        for status in (REGISTERED, FAILED, FAILED):
            await add_document(session, company, ["revenue"], status=status)
        await add_document(session, company, ["revenue"])
        return await document_statuses(session)

    assert in_transaction(migrated, add) == {
        "registered": 1,
        "failed": 2,
        "processed": 1,
    }
