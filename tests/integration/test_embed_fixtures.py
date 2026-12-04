"""Step 15's "Done when" on the fixtures: a real worker parses them with Docling,
chunks them, embeds the chunks with the running embeddings service and stores them.

Needs Docling's models (`make models`) and the embeddings service (`make up`).
An error and an import during embedding are tested in test_tasks.py.
"""

import asyncio
import functools
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pytest
from helpers import FIXTURES, all_processed, in_transaction, run_worker_until
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import ChunkingSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.ingestion.chunking import chunk_document
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.metadata import read_metadata
from financial_rag.ingestion.parsing.parser import Parser
from financial_rag.ingestion.reprocess import ReprocessResult, queue_older
from financial_rag.ingestion.tasks import PARSER_VERSION
from financial_rag.tei import count_tokens, embed

pytestmark = [pytest.mark.integration, pytest.mark.docling, pytest.mark.tei]

PDFS = sorted(FIXTURES.glob("*.pdf"))
METADATA = read_metadata(FIXTURES.parent / "metadata.csv")
SETTINGS = Settings(
    postgres_user="unused", postgres_password="unused", postgres_db="unused"
)
# Long enough to parse and embed every fixture on a CPU.
TIMEOUT_SECONDS = 600


class StoredChunk(NamedTuple):
    """Every column of a stored chunk but its id; the vector as a tuple."""

    position: int
    kind: str
    page: int
    page_to: int
    table_index: int | None
    searchable: bool
    company_id: int | None
    context: str
    text: str
    embedding: tuple[float, ...] | None


@pytest.fixture(scope="module")
def parser(tmp_path_factory: pytest.TempPathFactory) -> Parser:
    """One parser for all tests: the first test's worker parses the fixtures, and
    later ones load the saved output, as reprocessing does."""
    parser = Parser(SETTINGS.docling_models, tmp_path_factory.mktemp("parsed"))
    parser.load_models()
    return parser


@pytest.fixture
def settings(migrated: Settings, archive: Path, parser: Parser) -> Settings:
    """The fixtures imported with their metadata, and processed by a worker."""
    settings = migrated.model_copy(update={"archive_root": archive})
    in_transaction(settings, lambda session: import_archive(session, archive, METADATA))
    process_all(settings, parser)
    return settings


def process_all(settings: Settings, parser: Parser) -> None:
    asyncio.run(
        run_worker_until(settings, parser, all_processed, timeout=TIMEOUT_SECONDS)
    )


def stored(settings: Settings) -> dict[str, list[StoredChunk]]:
    """file_path -> its document's chunks, by position."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                Document.file_path,
                Chunk.position,
                Chunk.kind,
                Chunk.page,
                Chunk.page_to,
                Chunk.table_index,
                Chunk.searchable,
                Chunk.company_id,
                Chunk.context,
                Chunk.text,
                Chunk.embedding,
            )
            .join(Chunk, Chunk.document_id == Document.id)
            .order_by(Document.file_path, Chunk.position)
        )
        chunks: dict[str, list[StoredChunk]] = {}
        for path, *columns, vector in rows:
            embedding = None if vector is None else tuple(float(x) for x in vector)
            chunks.setdefault(path, []).append(StoredChunk(*columns, embedding))
        return chunks

    return in_transaction(settings, read)


def documents(settings: Settings) -> dict[str, tuple[str, int | None, str | None]]:
    """file_path -> status, company_id and parser_version."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                Document.file_path,
                Document.status,
                Document.company_id,
                Document.parser_version,
            )
        )
        return {path: tuple(rest) for path, *rest in rows}

    return in_transaction(settings, read)


def reprocess(settings: Settings, before: int) -> ReprocessResult:
    return in_transaction(settings, lambda session: queue_older(session, before))


def with_tei[T](work: Callable[[httpx.AsyncClient], Awaitable[T]]) -> T:
    """Run `work(client)` with a client of the running embeddings service."""

    async def main() -> T:
        async with httpx.AsyncClient(
            base_url=SETTINGS.embeddings.url,
            timeout=SETTINGS.embeddings.timeout_seconds,
        ) as client:
            return await work(client)

    return asyncio.run(main())


def test_every_chunk_is_stored_with_its_vector_and_company(
    settings: Settings, parser: Parser
) -> None:
    chunks = stored(settings)
    docs = documents(settings)
    assert sorted(chunks) == sorted(pdf.name for pdf in PDFS)
    assert {status for status, _, _ in docs.values()} == {"processed"}
    assert {version for _, _, version in docs.values()} == {str(PARSER_VERSION)}

    chunking: ChunkingSettings = settings.chunking
    for pdf in PDFS:
        stored_chunks = chunks[pdf.name]

        async def made(client: httpx.AsyncClient, pdf: Path = pdf) -> Any:
            count = functools.partial(count_tokens, client)
            return await chunk_document(parser.parse(pdf.read_bytes()), chunking, count)

        expected = with_tei(made)
        # What the chunker makes from the PDF, in the same order.
        assert [
            (c.position, c.kind, c.page, c.page_to, c.table_index, c.searchable, c.text)
            for c in stored_chunks
        ] == [
            (c.position, c.kind, c.page, c.page_to, c.table_index, c.searchable, c.text)
            for c in expected
        ]
        # The document's company; de_not_financial has none.
        _, company_id, _ = docs[pdf.name]
        assert {c.company_id for c in stored_chunks} == {company_id}
        assert {c.context for c in stored_chunks} == {""}

    assert docs["de_not_financial.pdf"][1] is None
    assert docs["de_basic.pdf"][1] is not None

    # Every searchable chunk has the vector TEI gives its text alone.
    searchable = [c for doc in chunks.values() for c in doc if c.searchable]
    assert len(searchable) == sum(len(doc) for doc in chunks.values())

    async def alone(client: httpx.AsyncClient) -> Any:
        return [(await embed(client, [c.text]))[0] for c in searchable]

    vectors = with_tei(alone)
    assert [c.embedding for c in searchable] == [tuple(v) for v in vectors]


def test_reprocessing_twice_gives_the_same_chunks(
    settings: Settings, parser: Parser
) -> None:
    first = stored(settings)

    for _ in range(2):
        result = reprocess(settings, before=PARSER_VERSION + 1)
        assert result == ReprocessResult(processed=len(PDFS), failed=0)
        process_all(settings, parser)
        assert stored(settings) == first


def test_a_step_10_document_gets_its_chunks_back(
    settings: Settings, parser: Parser
) -> None:
    before = stored(settings)

    async def as_step_10_left_it(session: AsyncSession) -> None:
        # Processed, without a version and without chunks.
        document_id = await session.scalar(
            select(Document.id).where(Document.file_path == "de_basic.pdf")
        )
        await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(parser_version=None)
        )

    in_transaction(settings, as_step_10_left_it)
    assert "de_basic.pdf" not in stored(settings)

    assert reprocess(settings, before=1) == ReprocessResult(processed=1, failed=0)
    process_all(settings, parser)

    assert stored(settings) == before
    assert documents(settings)["de_basic.pdf"][2] == str(PARSER_VERSION)
