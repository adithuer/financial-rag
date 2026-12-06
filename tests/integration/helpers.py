"""Helpers for the integration tests; fixtures are in conftest.py."""

import asyncio
import contextlib
import json
import secrets
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import EMBEDDING_DIM, Chunk, Company, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.documents import PROCESSED
from financial_rag.ingestion.parsing.model import (
    Box,
    Cell,
    ParsedDocument,
    Table,
    TextBlock,
)
from financial_rag.ingestion.queue import run_worker

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdfs"
BOX = Box(left=0, top=0, right=1, bottom=1)

# The question's vector, one close to it and one far from it. FakeTei gives
# every question a vector in the direction of NEAR.
NEAR = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
FAR = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)


class FakeParser:
    """Stands in for Parser, so a test needs no models; keeps the bytes it was
    given and returns `document`, by default one without text or tables."""

    def __init__(self, document: ParsedDocument | None = None) -> None:
        self.parsed: list[bytes] = []
        self.document = document or ParsedDocument(pages=[], items=[])

    def parse(self, pdf: bytes) -> ParsedDocument:
        self.parsed.append(pdf)
        return self.document


def report(sections: int) -> ParsedDocument:
    """`sections` headed paragraphs, then a table with a heading row and two rows."""
    items: list[TextBlock | Table] = []
    for i in range(sections):
        items += [
            TextBlock(
                label="section_header",
                text=f"Note {i}",
                page=1,
                box=BOX,
                furniture=False,
            ),
            TextBlock(
                label="text",
                text=f"Revenue grew in segment {i}.",
                page=1,
                box=BOX,
                furniture=False,
            ),
        ]
    rows = [["", "2024"], ["Revenue", "100"], ["Net income", "40"]]
    cells = [
        Cell(
            row=r,
            col=c,
            row_span=1,
            col_span=1,
            text=cell,
            page=2,
            box=None,
            header=r == 0,
        )
        for r, row in enumerate(rows)
        for c, cell in enumerate(row)
    ]
    items.append(Table(num_rows=3, num_cols=2, cells=cells))
    return ParsedDocument(pages=[], items=items)


class FakeTei:
    """Stands in for the embeddings service: one token per word, and a vector whose
    first value is the text's number of words. Keeps the texts of each /embed request.
    Stands in for the reranker too: a text's score is its number of words, and
    `reranked` keeps the question and texts of each /rerank request.

    `fail_at` is the /embed request, from 1, that fails. `while_embedding` runs
    in a thread during the first /embed request, as another process would.
    """

    def __init__(
        self,
        fail_at: int | None = None,
        while_embedding: Callable[[], object] | None = None,
    ) -> None:
        self.embedded: list[list[str]] = []
        self.reranked: list[tuple[str, list[str]]] = []
        self.fail_at = fail_at
        self.while_embedding = while_embedding

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle), base_url="http://tei"
        )

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/rerank":
            self.reranked.append((body["query"], body["texts"]))
            scores = [
                {"index": i, "score": float(len(text.split()))}
                for i, text in enumerate(body["texts"])
            ]
            # Best first, as TEI answers.
            return httpx.Response(200, json=sorted(scores, key=lambda s: -s["score"]))
        texts: list[str] = body["inputs"]
        if request.url.path == "/tokenize":
            tokens = [[{"id": 0, "text": word} for word in t.split()] for t in texts]
            return httpx.Response(200, json=tokens)
        assert request.url.path == "/embed"
        self.embedded.append(texts)
        if self.while_embedding and len(self.embedded) == 1:
            await asyncio.to_thread(self.while_embedding)
        if len(self.embedded) == self.fail_at:
            return httpx.Response(500, json={"error": "fake failure"})
        vectors = [[float(len(t.split()))] + [0.0] * (EMBEDDING_DIM - 1) for t in texts]
        return httpx.Response(200, json=vectors)


def in_transaction[T](
    settings: Settings, work: Callable[[AsyncSession], Awaitable[T]]
) -> T:
    """Run work in one committed transaction (rolled back if it raises)."""

    async def main() -> T:
        engine = create_engine(settings)
        try:
            async with create_sessionmaker(engine).begin() as session:
                return await work(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def statuses(settings: Settings) -> dict[int, str]:
    """Document id -> status."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(select(Document.id, Document.status))
        return dict(rows.all())

    return in_transaction(settings, read)


def jobs(settings: Settings) -> list[tuple[str, int]]:
    """(task name, document id) of every job in the queue, sorted; repeats stay."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            text(
                "SELECT task_name, (args->>'document_id')::bigint"
                " FROM procrastinate_jobs ORDER BY 2, 1"
            )
        )
        return [tuple(row) for row in rows]

    return in_transaction(settings, read)


async def run_worker_until(
    settings: Settings,
    parser: Any,
    done: Callable[[AsyncSession], Awaitable[bool]],
    timeout: float = 5,
) -> None:
    """Run a worker with `parser` until done() is true, then cancel it, which
    stops it cleanly."""
    worker = asyncio.create_task(run_worker(settings, parser))
    engine = create_engine(settings)
    try:
        async with asyncio.timeout(timeout):
            while True:
                async with create_sessionmaker(engine)() as session:
                    if await done(session):
                        break
                if worker.done():
                    worker.result()  # raises the worker's error, if any
                    raise AssertionError("The worker stopped on its own")
                await asyncio.sleep(0.1)
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker
        await engine.dispose()


async def all_processed(session: AsyncSession) -> bool:
    return set(await session.scalars(select(Document.status))) == {"processed"}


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
