"""Keyword and vector search against a real Postgres with pg_textsearch and pgvector.

The chunks are written directly, with small hand-made vectors: no parser, no TEI.
"""

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

import pytest
from helpers import FakeTei, in_transaction
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import BM25_INDEX, EMBEDDING_DIM, Chunk, Company, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.documents import (
    FAILED,
    MISSING,
    PROCESSED,
    REGISTERED,
    SOURCE_CHANGED,
    SUPERSEDED,
)
from financial_rag.query.search import Hit, keyword_search, search, vector_search

pytestmark = pytest.mark.integration

QUESTION = "total revenue growth rate"
# The question's vector, one close to it and one far from it. FakeTei gives
# every question a vector in the direction of NEAR.
NEAR = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
FAR = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)
RETRIEVAL = RetrievalSettings(
    candidates=50, rrf_k=60, results=10, table_tokens=3072, reranker=False
)
# A table chunk as the chunker writes it: caption, heading line, the line under
# it, then rows.
TABLE_TOP = "Segments (in millions)\n\n| Segment | 2024 |\n| --- | --- |"
CLOUD = "| Cloud | 120 |"
SERVICES = "| Services | 80 |"
HARDWARE = "| Hardware revenue growth | 40 |"


async def add_company(session: AsyncSession, name: str) -> int:
    company = Company(name=name)
    session.add(company)
    await session.flush()
    return company.id


async def add_document(
    session: AsyncSession,
    company_id: int,
    texts: Sequence[str],
    *,
    status: str = PROCESSED,
    vector: list[float] = FAR,
    searchable: bool = True,
) -> list[int]:
    """A document with one chunk per text, all with `vector`; the chunks' ids."""
    document_id = await new_document(session, company_id, status)
    chunks = [
        Chunk(
            document_id=document_id,
            company_id=company_id,
            position=position,
            kind="text" if searchable else "table",
            page=1,
            page_to=1,
            table_index=None if searchable else 0,
            searchable=searchable,
            context="",
            text=chunk_text,
            embedding=vector if searchable else None,
        )
        for position, chunk_text in enumerate(texts)
    ]
    session.add_all(chunks)
    await session.flush()
    return [chunk.id for chunk in chunks]


async def new_document(session: AsyncSession, company_id: int, status: str) -> int:
    document = Document(
        sha256=secrets.token_hex(32),
        file_path=f"{secrets.token_hex(4)}.pdf",
        file_size=1,
        file_mtime=datetime(2026, 1, 1, tzinfo=UTC),
        status=status,
        company_id=company_id,
    )
    session.add(document)
    await session.flush()
    return document.id


def table_text(*rows: str) -> str:
    return "\n".join([TABLE_TOP, *rows])


async def add_table(
    session: AsyncSession,
    company_id: int,
    parts: Sequence[Sequence[str]],
    *,
    rows: bool = False,
    vector: list[float] = FAR,
) -> list[int]:
    """A processed document with one table (table_index 0): a "table" chunk per
    part, part n on page n.

    With `rows`, as in row mode: the parts aren't searchable, and a "row" chunk
    follows for each of their rows, on its part's page. The ids of the parts,
    then of the rows.
    """
    document_id = await new_document(session, company_id, PROCESSED)
    pages = [(page, part) for page, part in enumerate(parts, start=1)]
    chunks = [
        Chunk(
            document_id=document_id,
            company_id=company_id,
            position=position,
            kind="table",
            page=page,
            page_to=page,
            table_index=0,
            searchable=not rows,
            context="",
            text=table_text(*part),
            embedding=None if rows else vector,
        )
        for position, (page, part) in enumerate(pages)
    ]
    if rows:
        chunks += [
            Chunk(
                document_id=document_id,
                company_id=company_id,
                position=position,
                kind="row",
                page=page,
                page_to=page,
                table_index=0,
                searchable=True,
                context="",
                text=table_text(row),
                embedding=vector,
            )
            for position, (page, row) in enumerate(
                ((page, row) for page, part in pages for row in part),
                start=len(parts),
            )
        ]
    session.add_all(chunks)
    await session.flush()
    return [chunk.id for chunk in chunks]


def rolled_back[T](
    settings: Settings, work: Callable[[AsyncSession], Awaitable[T]]
) -> T:
    """Run work in one transaction that is rolled back, so it may change the schema."""

    async def main() -> T:
        engine = create_engine(settings)
        try:
            async with create_sessionmaker(engine)() as session:
                result = await work(session)
                await session.rollback()
                return result
        finally:
            await engine.dispose()

    return asyncio.run(main())


def run_search(
    settings: Settings,
    question: str,
    company_ids: Sequence[int],
    tei: FakeTei | None = None,
    retrieval: RetrievalSettings = RETRIEVAL,
) -> list[list[Hit]]:
    async def work(session: AsyncSession) -> list[list[Hit]]:
        async with (tei or FakeTei()).client() as client:
            return await search(session, client, retrieval, question, company_ids)

    return in_transaction(settings, work)


def ids(results: list[list[Hit]]) -> list[list[int]]:
    return [[hit.chunk_id for hit in hits] for hits in results]


def keyword(settings: Settings, words: str, company_id: int | None) -> list[int]:
    return in_transaction(
        settings, lambda session: keyword_search(session, words, company_id, 50)
    )


def vector(settings: Settings, company_id: int | None) -> list[int]:
    return in_transaction(
        settings, lambda session: vector_search(session, NEAR, company_id, 50)
    )


def test_a_chunk_is_found_without_every_word_of_the_question(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        [partial, _] = await add_document(
            session,
            company,
            [
                "The segment reported higher revenue this year",
                "Unrelated paragraph about the board of directors",
            ],
        )
        return company, partial

    company, partial = in_transaction(migrated, add)

    # With the filter, Postgres scores the company's chunks one by one and
    # gives the unrelated one 0; without it, the BM25 index finds the matches.
    assert keyword(migrated, QUESTION, company) == [partial]
    assert keyword(migrated, QUESTION, None) == [partial]


def test_filtered_results_only_contain_the_chosen_company(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, int, int, int]:
        a, b = await add_company(session, "A"), await add_company(session, "B")
        [in_a] = await add_document(session, a, ["revenue growth"], vector=NEAR)
        [in_b] = await add_document(session, b, ["revenue growth"], vector=NEAR)
        return a, b, in_a, in_b

    a, b, in_a, in_b = in_transaction(migrated, add)

    assert keyword(migrated, QUESTION, a) == [in_a]
    assert keyword(migrated, QUESTION, b) == [in_b]
    assert vector(migrated, a) == [in_a]
    assert vector(migrated, b) == [in_b]
    assert set(keyword(migrated, QUESTION, None)) == {in_a, in_b}
    assert set(vector(migrated, None)) == {in_a, in_b}


def test_documents_with_any_other_status_are_never_returned(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        # Each matches better than the processed document's chunk.
        for status in (REGISTERED, SUPERSEDED, MISSING, SOURCE_CHANGED, FAILED):
            await add_document(
                session,
                company,
                ["total revenue growth rate"],
                status=status,
                vector=NEAR,
            )
        [processed] = await add_document(session, company, ["revenue"])
        return company, processed

    company, processed = in_transaction(migrated, add)

    for company_filter in (company, None):
        assert keyword(migrated, QUESTION, company_filter) == [processed]
        assert vector(migrated, company_filter) == [processed]


def test_the_filter_never_hides_matching_chunks_of_the_chosen_company(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        other, chosen = await add_company(session, "A"), await add_company(session, "B")
        # Far more chunks than the limit, each a better match than the chosen
        # company's.
        await add_document(
            session, other, ["revenue growth revenue growth"] * 200, vector=NEAR
        )
        [match] = await add_document(session, chosen, ["higher revenue this year"])
        return chosen, match

    chosen, match = in_transaction(migrated, add)

    assert keyword(migrated, QUESTION, chosen) == [match]
    assert vector(migrated, chosen) == [match]

    async def bm25_first(session: AsyncSession) -> tuple[int, list[int]]:
        """BM25 ranks first and the filter comes after it: the plan that could
        hide matches if the index stopped after `limit` chunks."""
        await session.execute(text("SET LOCAL enable_seqscan = off"))
        await session.execute(text("SET LOCAL enable_bitmapscan = off"))
        await session.execute(text("DROP INDEX ix_chunks_company_id"))
        scans = text("SELECT pg_stat_get_xact_numscans(CAST(:index AS regclass))")
        before = await session.scalar(scans, {"index": BM25_INDEX})
        ids = await keyword_search(session, QUESTION, chosen, 50)
        after = await session.scalar(scans, {"index": BM25_INDEX})
        return after - before, ids

    assert rolled_back(migrated, bm25_first) == (1, [match])


def test_chunks_that_arent_searchable_are_never_returned(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        # Row mode's whole table: stored next to its rows, never ranked.
        await add_document(
            session, company, ["total revenue growth rate"], searchable=False
        )
        [searchable] = await add_document(session, company, ["revenue"])
        return company, searchable

    company, searchable = in_transaction(migrated, add)

    for company_filter in (company, None):
        assert keyword(migrated, QUESTION, company_filter) == [searchable]
        assert vector(migrated, company_filter) == [searchable]


def test_keyword_search_keeps_working_with_a_generic_plan(
    migrated: Settings,
) -> None:
    """psycopg prepares a query after 5 runs, and Postgres may then plan it
    without the question's value."""

    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        [match] = await add_document(session, company, ["revenue growth"])
        return company, match

    company, match = in_transaction(migrated, add)

    async def repeated(session: AsyncSession) -> list[list[int]]:
        await session.execute(text("SET LOCAL plan_cache_mode = force_generic_plan"))
        return [await keyword_search(session, QUESTION, company, 50) for _ in range(7)]

    assert rolled_back(migrated, repeated) == [[match]] * 7


@pytest.mark.parametrize("words", ["the of", ""])
def test_words_that_match_nothing_find_nothing(migrated: Settings, words: str) -> None:
    async def add(session: AsyncSession) -> int:
        company = await add_company(session, "A")
        await add_document(session, company, ["the revenue of the year"])
        return company

    company = in_transaction(migrated, add)

    assert keyword(migrated, words, company) == []
    assert keyword(migrated, words, None) == []


def test_search_returns_one_list_per_company(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, int, int, int]:
        a, b = await add_company(session, "A"), await add_company(session, "B")
        [in_a] = await add_document(session, a, ["revenue growth"], vector=NEAR)
        [in_b] = await add_document(session, b, ["revenue growth"], vector=NEAR)
        return a, b, in_a, in_b

    a, b, in_a, in_b = in_transaction(migrated, add)

    results = run_search(migrated, QUESTION, [b, a])

    assert ids(results) == [[in_b], [in_a]]
    hit = results[1][0]
    assert (hit.company_id, hit.kind, hit.page, hit.page_to, hit.table_index) == (
        a,
        "text",
        1,
        1,
        None,
    )
    assert hit.text == "revenue growth"
    # First in both searches.
    assert hit.score == pytest.approx(2 / 61)


def test_search_without_a_company_covers_all_companies(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> set[int]:
        a, b = await add_company(session, "A"), await add_company(session, "B")
        return {
            *await add_document(session, a, ["revenue growth"]),
            *await add_document(session, b, ["revenue growth"]),
        }

    chunks = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [])

    assert {hit.chunk_id for hit in hits} == chunks


def test_search_merges_both_searches(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, list[int]]:
        company = await add_company(session, "A")
        # Found by words and vector, by vector only (no question word, and
        # second by id among the vectors at distance 0), and by words with a
        # vector far from the question's.
        both = await add_document(session, company, ["revenue growth"], vector=NEAR)
        vector_only = await add_document(
            session, company, ["board of directors"], vector=NEAR
        )
        words = await add_document(session, company, ["revenue"], vector=FAR)
        return company, both + words + vector_only

    company, expected = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [company])

    assert [hit.chunk_id for hit in hits] == expected
    assert [hit.score for hit in hits] == pytest.approx(
        [2 / 61, 1 / 62 + 1 / 63, 1 / 62]
    )


def test_names_of_every_named_company_are_removed_from_keyword_search(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> tuple[int, int, int, int, int]:
        visa = await add_company(session, "Visa Inc.")
        amex = await add_company(session, "American Express")
        # Same vector distance; the partnership chunk comes first by id.
        [partnership, revenue] = await add_document(
            session,
            visa,
            ["American Express partnership", "Visa revenue"],
            vector=NEAR,
        )
        [amex_revenue] = await add_document(session, amex, ["revenue"])
        return visa, amex, partnership, revenue, amex_revenue

    visa, amex, partnership, revenue, amex_revenue = in_transaction(migrated, add)
    question = "What was the revenue of Visa and American Express?"
    tei = FakeTei()

    results = run_search(migrated, question, [visa, amex], tei)

    # With American Express's name in the words, the partnership chunk would
    # match two of them and come first in Visa's list.
    assert ids(results) == [[revenue, partnership], [amex_revenue]]
    # Vector search gets the whole question.
    assert tei.embedded == [[question]]


def test_search_returns_at_most_the_configured_number_of_results(
    migrated: Settings,
) -> None:
    async def add(session: AsyncSession) -> int:
        company = await add_company(session, "A")
        await add_document(session, company, [f"revenue {i}" for i in range(15)])
        return company

    company = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [company])

    assert len(hits) == RETRIEVAL.results


def test_a_part_of_a_table_comes_back_as_the_whole_table(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        [_, second] = await add_table(session, company, [[CLOUD, SERVICES], [HARDWARE]])
        return company, second

    company, second = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [company])

    # Both parts are among the candidates (both vectors); the table takes one
    # place, at the rank of the part that matched the words.
    assert [hit.chunk_id for hit in hits] == [second]
    hit = hits[0]
    assert (hit.kind, hit.page, hit.page_to, hit.table_index) == ("table", 1, 2, 0)
    assert hit.text == table_text(CLOUD, SERVICES, HARDWARE)
    assert hit.score == pytest.approx(1 / 61 + 1 / 62)


def test_a_row_comes_back_as_its_whole_table(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> tuple[int, int]:
        company = await add_company(session, "A")
        [_, _, _, hardware] = await add_table(
            session, company, [[CLOUD, SERVICES, HARDWARE]], rows=True
        )
        return company, hardware

    company, hardware = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [company])

    assert [hit.chunk_id for hit in hits] == [hardware]
    hit = hits[0]
    assert (hit.kind, hit.page, hit.page_to) == ("table", 1, 1)
    assert hit.text == table_text(CLOUD, SERVICES, HARDWARE)


@pytest.mark.parametrize("rows", [False, True])
def test_a_table_over_the_limit_comes_back_as_the_part_or_row_that_matched(
    migrated: Settings, rows: bool
) -> None:
    async def add(session: AsyncSession) -> int:
        company = await add_company(session, "A")
        await add_table(session, company, [[CLOUD, SERVICES], [HARDWARE]], rows=rows)
        return company

    company = in_transaction(migrated, add)
    # FakeTei counts words: the whole table has more than 10.
    small = RETRIEVAL.model_copy(update={"table_tokens": 10})

    [hits] = run_search(migrated, QUESTION, [company], retrieval=small)

    [hit] = hits
    assert (hit.kind, hit.page, hit.page_to) == ("row" if rows else "table", 2, 2)
    assert hit.text == table_text(HARDWARE)


def test_a_table_takes_one_place_among_the_results(migrated: Settings) -> None:
    async def add(session: AsyncSession) -> int:
        company = await add_company(session, "A")
        # 12 rows that both searches rank above the three text chunks.
        products = [f"| Product {i} revenue growth | {i} |" for i in range(12)]
        await add_table(session, company, [products], rows=True, vector=NEAR)
        await add_document(session, company, ["revenue"] * 3, vector=FAR)
        return company

    company = in_transaction(migrated, add)

    [hits] = run_search(migrated, QUESTION, [company])

    # One place per table before the cut to 10: otherwise the 10 best rows
    # would leave a single result.
    assert [hit.kind for hit in hits] == ["table", "text", "text", "text"]
