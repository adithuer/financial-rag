"""The pipeline for one document. The job queue runs it; this module doesn't know the queue."""

import asyncio
import functools
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.config import ChunkingSettings
from financial_rag.db.models import Chunk, Company, Document, ReviewItem
from financial_rag.ingestion.chunking import Chunk as NewChunk
from financial_rag.ingestion.chunking import chunk_document
from financial_rag.ingestion.documents import (
    FAILED,
    PROCESSED,
    REGISTERED,
    SOURCE_CHANGED,
)
from financial_rag.ingestion.parsing.model import ParsedDocument
from financial_rag.tei import count_tokens, embed

if TYPE_CHECKING:
    # Not imported at runtime: it loads Docling, which takes seconds, and every
    # command imports this module.
    from financial_rag.ingestion.parsing.parser import Parser

logger = logging.getLogger(__name__)

# review_items.status of a new item.
OPEN = "open"

# Stored in documents.parser_version of every document this code processes.
# Raise it when a document processed again would get other chunks or vectors:
# a new Docling version, the merge rules, the chunker, the chunking settings or
# the embedding model. `financial-rag reprocess --before <new version>` then
# queues the documents processed before. After a Docling upgrade, also set a new
# parsed_root: saved parser output is named only after the PDF's hash, so the
# old output would be used again.
PARSER_VERSION = 1


async def process_document(
    sessions: async_sessionmaker[AsyncSession],
    archive_root: Path,
    parser: "Parser",
    chunking: ChunkingSettings,
    tei: httpx.AsyncClient,
    document_id: int,
) -> None:
    """Parse, chunk and embed a registered document and store its chunks; skip
    any other.

    The new chunks replace the old ones in the transaction that sets the
    document processed, so an error, also during embedding, stores nothing.
    A missing file raises FileNotFoundError, so the job is retried: a failed
    mount must not turn every document into a review item. So does a company
    or report year that `chunking.context` writes into the chunks and that an
    import changed meanwhile: the retry writes the new one.
    """
    async with sessions() as session:
        document = await session.get_one(Document, document_id)
        company = await session.scalar(
            select(Company.name).where(Company.id == document.company_id)
        )
    if not _is_registered(document):
        return
    company_id, year = document.company_id, document.report_year

    # No transaction or lock during the slow part: parsing and embedding can
    # take minutes.
    path, registered = document.file_path, document.sha256
    pdf, current = await asyncio.to_thread(_read, archive_root / path)
    new: list[tuple[NewChunk, list[float] | None]] = []
    # Never parse a different file than the one that was registered: these are
    # the bytes that were hashed.
    if current == registered:
        parsed = await asyncio.to_thread(parser.parse, pdf)
        new = await _embedded_chunks(parsed, chunking, tei, company, year)

    async with sessions.begin() as session:
        # Locked and checked again, so a concurrent import never loses its
        # status change: it either waits for this transaction, or this one
        # waits and reads it.
        document = await session.get_one(Document, document_id, with_for_update=True)
        if not _is_registered(document):
            return
        if current != registered:
            if document.file_path != path:
                # Not a changed file: the retry reads the new path.
                raise RuntimeError(f"{path} moved to {document.file_path} meanwhile")
            document.status = SOURCE_CHANGED
            session.add(
                ReviewItem(
                    document_id=document.id,
                    check_name=SOURCE_CHANGED,
                    details={
                        "file_path": path,
                        "registered_sha256": registered,
                        "current_sha256": current,
                    },
                    status=OPEN,
                )
            )
            logger.warning(
                "Document %s not processed: %s changed since it was registered",
                document_id,
                path,
            )
            return
        if ("company" in chunking.context and document.company_id != company_id) or (
            "year" in chunking.context and document.report_year != year
        ):
            raise RuntimeError(
                f"The company or report year of document {document_id} changed "
                "meanwhile, and the chunks' context lines have the old one"
            )
        await session.execute(delete(Chunk).where(Chunk.document_id == document.id))
        if new:
            await session.execute(
                insert(Chunk),
                [
                    {
                        **chunk.model_dump(),
                        "document_id": document.id,
                        # Read under the lock, so a concurrent import that
                        # changes it either comes first or updates these chunks.
                        "company_id": document.company_id,
                        "embedding": vector,
                    }
                    for chunk, vector in new
                ],
            )
        document.status = PROCESSED
        document.parser_version = str(PARSER_VERSION)
    logger.info("Processed document %s", document_id)


async def _embedded_chunks(
    document: ParsedDocument,
    chunking: ChunkingSettings,
    tei: httpx.AsyncClient,
    company: str | None,
    year: int | None,
) -> list[tuple[NewChunk, list[float] | None]]:
    """The document's chunks, each with its vector; only searchable chunks get one."""
    chunks = await chunk_document(
        document, chunking, functools.partial(count_tokens, tei), company, year
    )
    vectors = iter(
        await embed(tei, [chunk.text for chunk in chunks if chunk.searchable])
    )
    return [(chunk, next(vectors) if chunk.searchable else None) for chunk in chunks]


def _is_registered(document: Document) -> bool:
    if document.status == REGISTERED:
        return True
    # Superseded or missing since it was queued, or already processed.
    logger.info("Skipped document %s: status is %s", document.id, document.status)
    return False


def _read(path: Path) -> tuple[bytes, str]:
    """The file's bytes and their SHA-256."""
    content = path.read_bytes()
    return content, hashlib.sha256(content).hexdigest()


async def mark_failed(
    sessions: async_sessionmaker[AsyncSession], document_id: int, error: Exception
) -> None:
    """Record that processing failed for good; the traceback is in the log."""
    async with sessions.begin() as session:
        # Locked and checked like in process_document: a document that an
        # import marked superseded or missing meanwhile keeps that status.
        document = await session.get_one(Document, document_id, with_for_update=True)
        if document.status == REGISTERED:
            document.status = FAILED
            document.error = f"{type(error).__name__}: {error}"
