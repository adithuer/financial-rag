"""The pipeline for one document. The job queue runs it; this module doesn't know the queue."""

import asyncio
import logging
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.db.models import Document, ReviewItem
from financial_rag.ingestion.documents import (
    FAILED,
    PROCESSED,
    REGISTERED,
    SOURCE_CHANGED,
    file_sha256,
)

logger = logging.getLogger(__name__)

# review_items.status of a new item.
OPEN = "open"


async def process_document(
    sessions: async_sessionmaker[AsyncSession], archive_root: Path, document_id: int
) -> None:
    """Run the pipeline stages for a registered document; skip any other.

    A missing file raises FileNotFoundError, so the job is retried: a failed
    mount must not turn every document into a review item.
    """
    async with sessions.begin() as session:
        # Locked, so a concurrent import never loses its status change: it
        # either waits for this transaction, or this one waits and reads it.
        document = await session.get_one(Document, document_id, with_for_update=True)
        if document.status != REGISTERED:
            # Superseded or missing since it was queued, or already processed.
            logger.info(
                "Skipped document %s: status is %s", document_id, document.status
            )
            return
        # Never read a different file than the one that was registered.
        current = await asyncio.to_thread(
            file_sha256, archive_root / document.file_path
        )
        if current != document.sha256:
            document.status = SOURCE_CHANGED
            session.add(
                ReviewItem(
                    document_id=document.id,
                    check_name=SOURCE_CHANGED,
                    details={
                        "file_path": document.file_path,
                        "registered_sha256": document.sha256,
                        "current_sha256": current,
                    },
                    status=OPEN,
                )
            )
            logger.warning(
                "Document %s not processed: %s changed since it was registered",
                document_id,
                document.file_path,
            )
            return
        # TODO(step 10): the pipeline stages run here, in order.
        document.status = PROCESSED
    logger.info("Processed document %s", document_id)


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
