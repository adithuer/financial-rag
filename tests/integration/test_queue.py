"""The job queue against a real Postgres: enqueue() and run_worker()."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from helpers import FakeParser, in_transaction, jobs, statuses
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.queue import RETRIES, enqueue, run_worker

pytestmark = pytest.mark.integration


@pytest.fixture
def settings_with_archive(migrated: Settings, archive: Path) -> Settings:
    return migrated.model_copy(update={"archive_root": archive})


@pytest.fixture
def ids(migrated: Settings, archive: Path) -> list[int]:
    """Import the fixture PDFs, which queues them; their document ids."""

    async def work(session: AsyncSession) -> Any:
        await import_archive(session, archive)
        return sorted(await session.scalars(select(Document.id)))

    return in_transaction(migrated, work)


async def run_worker_until(
    settings: Settings,
    done: Callable[[AsyncSession], Awaitable[bool]],
    timeout: float = 5,
) -> None:
    """Run a worker until done() is true, then cancel it, which stops it cleanly."""
    worker = asyncio.create_task(run_worker(settings, FakeParser()))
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


async def none_registered(session: AsyncSession) -> bool:
    return "registered" not in set(await session.scalars(select(Document.status)))


def test_jobs_are_committed_with_the_transaction(
    migrated: Settings, ids: list[int]
) -> None:
    class Rollback(Exception):
        pass

    async def enqueue_then_fail(session: AsyncSession) -> None:
        await enqueue(session, ids)
        raise Rollback

    before = jobs(migrated)  # the import's jobs

    with pytest.raises(Rollback):
        in_transaction(migrated, enqueue_then_fail)
    assert jobs(migrated) == before

    in_transaction(migrated, lambda session: enqueue(session, ids))
    assert jobs(migrated) == sorted(before + [("process_document", id) for id in ids])


def test_enqueue_nothing_queues_nothing(migrated: Settings) -> None:
    in_transaction(migrated, lambda session: enqueue(session, []))
    assert jobs(migrated) == []


def test_worker_processes_queued_documents_and_stops_cleanly(
    settings_with_archive: Settings, ids: list[int]
) -> None:
    settings = settings_with_archive  # the import in ids queued every document

    asyncio.run(run_worker_until(settings, all_processed))

    assert statuses(settings) == dict.fromkeys(ids, "processed")
    # A worker that stopped cleanly has unregistered itself.
    workers = in_transaction(
        settings,
        lambda session: session.scalar(
            text("SELECT count(*) FROM procrastinate_workers")
        ),
    )
    assert workers == 0


def test_failing_document_is_retried_then_marked_failed(
    settings_with_archive: Settings, ids: list[int]
) -> None:
    settings = settings_with_archive
    (settings.archive_root / "de_basic.pdf").unlink()

    # 1 + RETRIES attempts, RETRY_WAIT_SECONDS apart.
    asyncio.run(run_worker_until(settings, none_registered, timeout=30))

    async def read(session: AsyncSession) -> Any:
        documents = await session.execute(
            select(Document.file_path, Document.status, Document.error)
        )
        jobs = await session.execute(
            text(
                "SELECT (args->>'document_id')::bigint, status::text, attempts"
                " FROM procrastinate_jobs"
            )
        )
        return {path: (status, error) for path, status, error in documents}, {
            document_id: (status, attempts) for document_id, status, attempts in jobs
        }

    documents, jobs = in_transaction(settings, read)
    status, error = documents.pop("de_basic.pdf")
    assert status == "failed"
    assert error is not None and error.startswith("FileNotFoundError: ")
    assert set(documents.values()) == {("processed", None)}
    # Every attempt counts; each of the others ran exactly once.
    assert sorted(jobs.values()) == sorted(
        [("failed", 1 + RETRIES)] + [("succeeded", 1)] * (len(ids) - 1)
    )
