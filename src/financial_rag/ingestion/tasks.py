"""The pipeline for one document. The job queue runs it; this module doesn't know the queue."""

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.db.models import Document, ReviewItem
from financial_rag.ingestion.documents import (
    FAILED,
    PROCESSED,
    REGISTERED,
    SOURCE_CHANGED,
)

if TYPE_CHECKING:
    # Not imported at runtime: it loads Docling, which takes seconds, and every
    # command imports this module.
    from financial_rag.ingestion.parsing.parser import Parser

logger = logging.getLogger(__name__)

# review_items.status of a new item.
OPEN = "open"


async def process_document(
    sessions: async_sessionmaker[AsyncSession],
    archive_root: Path,
    parser: "Parser",
    document_id: int,
) -> None:
    """Run the pipeline stages for a registered document; skip any other.

    A missing file raises FileNotFoundError, so the job is retried: a failed
    mount must not turn every document into a review item.
    """
    async with sessions() as session:
        document = await session.get_one(Document, document_id)
    if not _is_registered(document):
        return

    # No transaction or lock during the slow part: parsing can take minutes.
    path, registered = document.file_path, document.sha256
    pdf, current = await asyncio.to_thread(_read, archive_root / path)
    # Never parse a different file than the one that was registered: these are
    # the bytes that were hashed.
    if current == registered:
        # TODO(step 15): chunk (step 14) and embed the parsed document.
        await asyncio.to_thread(parser.parse, pdf)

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
        document.status = PROCESSED
    logger.info("Processed document %s", document_id)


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
