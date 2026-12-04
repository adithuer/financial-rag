"""Queue the documents that an older version of the pipeline processed, or that failed."""

from dataclasses import dataclass

from sqlalchemy import Integer, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Document
from financial_rag.ingestion.documents import FAILED, PROCESSED, REGISTERED
from financial_rag.ingestion.queue import enqueue


@dataclass(frozen=True)
class ReprocessResult:
    processed: int
    failed: int


async def queue_older(session: AsyncSession, before: int) -> ReprocessResult:
    """Queue every processed or failed document whose parser_version is below
    `before` or empty, as for documents processed before step 15; never commits.

    They become registered again, without their error, and get a job in the
    same transaction, so a worker processes them like new documents and
    replaces their chunks. Each UPDATE locks its rows and checks them again, so
    a document that an import changed meanwhile keeps that change.
    """
    # TODO(step 26): documents leave search while they are queued; keep their
    # old chunks searchable once users depend on it.
    older = or_(
        Document.parser_version.is_(None),
        Document.parser_version.cast(Integer) < before,
    )
    ids: dict[str, list[int]] = {}
    for status in (PROCESSED, FAILED):
        ids[status] = list(
            await session.scalars(
                update(Document)
                .where(Document.status == status, older)
                .values(status=REGISTERED, error=None)
                .returning(Document.id)
                .execution_options(synchronize_session=False)
            )
        )
    await enqueue(session, ids[PROCESSED] + ids[FAILED])
    return ReprocessResult(processed=len(ids[PROCESSED]), failed=len(ids[FAILED]))
