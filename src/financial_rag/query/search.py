"""Search: the chunks that best answer a question, inside the companies it is about.

Both searches only rank searchable chunks of processed documents, and only
those of the given company: the filter is part of the query, so nothing of
another company takes a place in the results. By default, keyword search (BM25)
doesn't see the companies' names: after the filter, every chunk belongs to the
company, and chunks that repeat its name would still rank higher. Reciprocal
rank fusion (RRF) merges the two result lists, and the reranker can reorder
the best of them. By default, a table takes one place, and comes back whole if
it isn't too long. The settings can turn each search, the names, the whole
tables and the reranker on or off, so steps 17 and 18 can measure them.
"""

import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import httpx
from sqlalchemy import (
    ColumnExpressionArgument,
    Float,
    Text,
    cast,
    func,
    select,
    tuple_,
)
from sqlalchemy.dialects.postgresql import REGCONFIG, TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import KeywordRanking, RetrievalSettings, Search
from financial_rag.db.models import BM25_INDEX, Chunk, Document
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.query.companies import company_keys, normalize
from financial_rag.tei import count_tokens, embed, rerank

# A word as normalize reads it: dots belong to the word, so "S.A." is one word
# and normalizes to "sa", as it does in the whole question.
_WORD = re.compile(r"(?:[^\W_]|\.)+")
# The line under a table chunk's heading line, such as "| --- | --- |".
_SEPARATOR = re.compile(r"^\|(?: --- \|)+$", re.MULTILINE)
# The text configuration of ts_rank_cd's search, as the BM25 index's text_config.
_ENGLISH = cast("english", REGCONFIG)


@dataclass(frozen=True)
class Hit:
    """A search result: a chunk with its place in the document and its score.

    For a table, the text is the whole table if it fits; chunk_id is still the
    part or row that matched.
    """

    chunk_id: int
    document_id: int
    company_id: int | None
    # "text", "table" or "row", as in chunks.kind.
    kind: str
    # First and last page.
    page: int
    page_to: int
    table_index: int | None
    # From rrf, or with retrieval.reranker the reranker's score: the higher,
    # the better.
    score: float
    text: str


async def search(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    settings: RetrievalSettings,
    question: str,
    company_ids: Sequence[int],
    excluded_documents: Collection[int] = (),
) -> list[list[Hit]]:
    """The best chunks for the question: one list per company, best first.

    The lists follow company_ids; without company ids, there is one list over
    all companies. Each company gets its own search. Only the searches in
    `settings.searches` run. Those in `settings.names_removed_from` get the
    question without the names of all given companies, as a chunk of one
    company that names another would rank higher too; the others get it as it
    is. Each search passes `settings.candidates` chunks to rrf, and the best
    `settings.results` become hits. With `settings.whole_tables`, the parts and
    rows of a table take one place, at the best one's rank, and a table's hit
    has the whole table if it has at most `settings.table_tokens` tokens.
    With `settings.reranker`, the reranker puts the first
    `settings.rerank_candidates` in its own order before the cut to
    `settings.results`; it reads the whole question and each candidate's own
    text, so a table's part or row, not the whole table. Chunks of
    `excluded_documents` are never found, as if they weren't indexed (step 20
    hides a question's PDF with it). `tei` and `reranker` have the two
    services' URLs as their base URLs.
    """
    keys = await company_keys(session, company_ids)

    def text_for(name: Search) -> str:
        if name in settings.names_removed_from:
            return without_names(question, keys)
        return question

    words = text_for("keyword") if "keyword" in settings.searches else None
    vector = None
    if "vector" in settings.searches:
        [vector] = await embed(tei, [text_for("vector")])
    scopes: Sequence[int | None] = company_ids or [None]
    results = []
    for company_id in scopes:
        rankings = []
        if words is not None:
            rankings.append(
                await keyword_search(
                    session,
                    words,
                    company_id,
                    settings.candidates,
                    settings.keyword_ranking,
                    excluded_documents,
                )
            )
        if vector is not None:
            rankings.append(
                await vector_search(
                    session,
                    vector,
                    company_id,
                    settings.candidates,
                    excluded_documents,
                )
            )
        hits = await _hits(session, rrf(rankings, settings.rrf_k))
        if settings.whole_tables:
            hits = _one_per_table(hits)
        if settings.reranker:
            candidates = hits[: settings.rerank_candidates]
            hits = await _reranked(reranker, question, candidates)
        hits = hits[: settings.results]
        if settings.whole_tables:
            hits = await _whole_tables(session, tei, hits, settings.table_tokens)
        results.append(hits)
    return results


def rrf(rankings: Sequence[Sequence[int]], k: int) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: (id, score) pairs, best first, ties by id.

    Each id gets 1 / (k + rank) from every ranking it is in, with ranks counted
    from 1. Only ranks count, so the two searches' scores need no common scale.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


async def _hits(session: AsyncSession, fused: list[tuple[int, float]]) -> list[Hit]:
    """The chunks as hits, in the order of `fused`; without their vectors."""
    rows = await session.execute(
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.company_id,
            Chunk.kind,
            Chunk.page,
            Chunk.page_to,
            Chunk.table_index,
            Chunk.text,
        ).where(Chunk.id.in_([chunk_id for chunk_id, _ in fused]))
    )
    chunks = {row.id: row for row in rows}
    return [
        Hit(
            chunk_id=chunk_id,
            document_id=chunks[chunk_id].document_id,
            company_id=chunks[chunk_id].company_id,
            kind=chunks[chunk_id].kind,
            page=chunks[chunk_id].page,
            page_to=chunks[chunk_id].page_to,
            table_index=chunks[chunk_id].table_index,
            score=score,
            text=chunks[chunk_id].text,
        )
        for chunk_id, score in fused
    ]


async def _reranked(
    reranker: httpx.AsyncClient, question: str, hits: list[Hit]
) -> list[Hit]:
    """The hits in the reranker's order, each with its score; ties by chunk id."""
    scores = await rerank(reranker, question, [hit.text for hit in hits])
    scored = [
        replace(hit, score=score) for hit, score in zip(hits, scores, strict=True)
    ]
    return sorted(scored, key=lambda hit: (-hit.score, hit.chunk_id))


def _one_per_table(hits: list[Hit]) -> list[Hit]:
    """The hits without a table's parts and rows after its first one."""
    seen: set[tuple[int, int]] = set()
    kept = []
    for hit in hits:
        if hit.table_index is not None:
            table = (hit.document_id, hit.table_index)
            if table in seen:
                continue
            seen.add(table)
        kept.append(hit)
    return kept


@dataclass(frozen=True)
class _WholeTable:
    text: str
    page: int
    page_to: int


async def _whole_tables(
    session: AsyncSession, tei: httpx.AsyncClient, hits: list[Hit], limit: int
) -> list[Hit]:
    """The hits, each part or row of a table replaced by its whole table if
    that has at most `limit` tokens.

    The whole table is made of the table's "table" chunks: its parts, or in
    row mode the table stored next to its rows. Only tables longer than their
    hit are counted, all in one request.
    """
    tables = {
        (hit.document_id, hit.table_index)
        for hit in hits
        if hit.table_index is not None
    }
    rows = await session.execute(
        select(
            Chunk.document_id, Chunk.table_index, Chunk.page, Chunk.page_to, Chunk.text
        )
        .where(
            Chunk.kind == "table",
            tuple_(Chunk.document_id, Chunk.table_index).in_(list(tables)),
        )
        .order_by(Chunk.position)
    )
    parts = defaultdict(list)
    for row in rows:
        parts[(row.document_id, row.table_index)].append(row)
    wholes = {
        table: _WholeTable(
            text=whole_table([part.text for part in table_parts]),
            page=min(part.page for part in table_parts),
            page_to=max(part.page_to for part in table_parts),
        )
        for table, table_parts in parts.items()
    }
    # Hit's chunk id -> its whole table, if that is more than the hit.
    larger: dict[int, _WholeTable] = {}
    for hit in hits:
        if hit.table_index is not None:
            whole = wholes[(hit.document_id, hit.table_index)]
            if whole.text != hit.text:
                larger[hit.chunk_id] = whole
    counts = await count_tokens(tei, [whole.text for whole in larger.values()])
    fits = {
        chunk_id: whole
        for (chunk_id, whole), tokens in zip(larger.items(), counts, strict=True)
        if tokens <= limit
    }
    return [
        replace(
            hit,
            kind="table",
            page=fits[hit.chunk_id].page,
            page_to=fits[hit.chunk_id].page_to,
            text=fits[hit.chunk_id].text,
        )
        if hit.chunk_id in fits
        else hit
        for hit in hits
    ]


def whole_table(parts: Sequence[str]) -> str:
    """A table's chunks, in order, as one: caption and heading once, then the
    rows of every part.

    Each part begins like the first one, with the caption, the heading line
    and the line under it; the later parts lose that beginning. A part that
    didn't begin with it would be kept whole.
    """
    separator = _SEPARATOR.search(parts[0])
    beginning = parts[0][: separator.end()] if separator else ""
    rows = [part.removeprefix(beginning).removeprefix("\n") for part in parts[1:]]
    return "\n".join([parts[0], *rows])


def without_names(question: str, keys: Collection[str]) -> str:
    """The question with the keys cut out where they appear as whole words.

    Keys are company_keys: names and aliases as normalize writes them. Words
    are compared after normalize, so case, accents and dots don't matter; from
    left to right, the longest key wins. The words of a match are cut out of
    the question together with what lies between them ("Coca-Cola"); the rest
    stays as written, and repeated whitespace becomes one space.
    """
    words = [
        (match.start(), match.end(), normalized)
        for match in _WORD.finditer(question)
        if (normalized := normalize(match[0]))
    ]
    longest = max((key.count(" ") + 1 for key in keys), default=0)
    cuts: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        for length in range(min(longest, len(words) - start), 0, -1):
            if " ".join(word for _, _, word in words[start : start + length]) in keys:
                cuts.append((words[start][0], words[start + length - 1][1]))
                start += length
                break
        else:
            start += 1
    kept, end = [], 0
    for cut_start, cut_end in cuts:
        kept.append(question[end:cut_start])
        end = cut_end
    kept.append(question[end:])
    return " ".join("".join(kept).split())


async def keyword_search(
    session: AsyncSession,
    words: str,
    company_id: int | None,
    limit: int,
    ranking: KeywordRanking,
    excluded_documents: Collection[int] = (),
) -> list[int]:
    """Ids of the chunks that best match the words, best first, ranked by BM25
    or ts_rank_cd.

    A chunk needs at least one of the words, not all of them. Without
    company_id, all companies' chunks take part; chunks of excluded_documents
    never do.
    """
    if ranking == "ts_rank_cd":
        return await _ts_rank_cd_search(
            session, words, company_id, limit, excluded_documents
        )
    return await _bm25_search(session, words, company_id, limit, excluded_documents)


async def _bm25_search(
    session: AsyncSession,
    words: str,
    company_id: int | None,
    limit: int,
    excluded_documents: Collection[int],
) -> list[int]:
    """BM25 from pg_textsearch, with word statistics over all searchable chunks.

    pg_textsearch also scores chunks without any of the words (0) when Postgres
    filters by company before it scores; those are left out, so the result
    doesn't depend on the plan.
    """
    # Negative: the better the match, the lower the score.
    score = (
        Chunk.text.op("<@>", return_type=Float)(func.to_bm25query(words, BM25_INDEX))
    ).label("score")
    # Ties are ordered outside, so the inner query can use the index's order.
    ranked = (
        select(Chunk.id, score)
        .join(Document, Document.id == Chunk.document_id)
        .where(*_filter(company_id, excluded_documents))
        .order_by(score)
        .limit(limit)
        .subquery()
    )
    ids = await session.scalars(
        select(ranked.c.id)
        .where(ranked.c.score < 0)
        .order_by(ranked.c.score, ranked.c.id)
    )
    return list(ids)


async def _ts_rank_cd_search(
    session: AsyncSession,
    words: str,
    company_id: int | None,
    limit: int,
    excluded_documents: Collection[int],
) -> list[int]:
    """Postgres's own ranking, ts_rank_cd: how many of the words a chunk has and
    how close together they are, without statistics over other chunks.

    The same English stemming and stop words as the BM25 index. There is no
    index: each chunk the filter leaves is read, which is only fast inside one
    company. Ties by chunk id.
    """
    # plainto_tsquery joins the words with &; any one of them is enough here,
    # as with BM25. A word only keeps a "&" inside a URL, which then matches
    # nothing.
    query = cast(
        func.replace(cast(func.plainto_tsquery(_ENGLISH, words), Text), "&", "|"),
        TSQUERY,
    )
    document = func.to_tsvector(_ENGLISH, Chunk.text)
    ids = await session.scalars(
        select(Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(*_filter(company_id, excluded_documents), document.bool_op("@@")(query))
        .order_by(func.ts_rank_cd(document, query).desc(), Chunk.id)
        .limit(limit)
    )
    return list(ids)


async def vector_search(
    session: AsyncSession,
    vector: Sequence[float],
    company_id: int | None,
    limit: int,
    excluded_documents: Collection[int] = (),
) -> list[int]:
    """Ids of the chunks closest to the vector by cosine distance, best first.

    Exact: there is no vector index, so every chunk the filter leaves is
    compared. Without company_id, all companies' chunks take part; chunks of
    excluded_documents never do.
    """
    ids = await session.scalars(
        select(Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(*_filter(company_id, excluded_documents))
        .order_by(Chunk.embedding.cosine_distance(vector), Chunk.id)
        .limit(limit)
    )
    return list(ids)


def _filter(
    company_id: int | None, excluded_documents: Collection[int]
) -> list[ColumnExpressionArgument[bool]]:
    """Searchable chunks of processed documents, of the company if one is given,
    without those of excluded_documents.

    `searchable` as it is written in the BM25 index's WHERE, so Postgres sees
    that the index covers the query.
    """
    conditions: list[ColumnExpressionArgument[bool]] = [
        Chunk.searchable,
        Document.status == PROCESSED,
    ]
    if company_id is not None:
        conditions.append(Chunk.company_id == company_id)
    if excluded_documents:
        conditions.append(Chunk.document_id.not_in(excluded_documents))
    return conditions
