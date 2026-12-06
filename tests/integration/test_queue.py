"""The job queue against a real Postgres: enqueue() and run_worker()."""

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from helpers import (
    FakeParser,
    all_processed,
    in_transaction,
    jobs,
    run_worker_until,
    statuses,
)
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.ingestion import queue
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.parsing.model import ParsedDocument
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

    asyncio.run(run_worker_until(settings, FakeParser(), all_processed))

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
    asyncio.run(run_worker_until(settings, FakeParser(), none_registered, timeout=30))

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


class FailsOnce(FakeParser):
    """Fails the `at`-th document it is given, from 1, after `seconds`; parses
    the others like FakeParser."""

    def __init__(self, at: int, seconds: float) -> None:
        super().__init__()
        self.at, self.seconds, self.calls = at, seconds, 0

    def parse(self, pdf: bytes) -> ParsedDocument:
        self.calls += 1
        if self.calls == self.at:
            time.sleep(self.seconds)
            raise RuntimeError("fails once")
        return super().parse(pdf)


def run_until_done(settings: Settings, parser: FakeParser, timeout: float = 30) -> None:
    asyncio.run(
        asyncio.wait_for(run_worker(settings, parser, until_done=True), timeout)
    )


def registered_workers(settings: Settings) -> Any:
    return in_transaction(
        settings,
        lambda session: session.scalar(
            text("SELECT count(*) FROM procrastinate_workers")
        ),
    )


def test_until_done_the_worker_returns_once_every_document_is_processed(
    settings_with_archive: Settings, ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue, "DONE_CHECK_SECONDS", 0.2)

    run_until_done(settings_with_archive, FakeParser())

    assert statuses(settings_with_archive) == dict.fromkeys(ids, "processed")
    assert registered_workers(settings_with_archive) == 0


def test_until_done_the_worker_waits_for_a_running_job_and_its_retry(
    settings_with_archive: Settings, ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue, "DONE_CHECK_SECONDS", 0.2)
    # The last document fails slowly: checks find no waiting job while it
    # runs, then only its retry, scheduled RETRY_WAIT_SECONDS later.
    parser = FailsOnce(at=len(ids), seconds=1)

    run_until_done(settings_with_archive, parser)

    assert statuses(settings_with_archive) == dict.fromkeys(ids, "processed")
    attempts = in_transaction(
        settings_with_archive,
        lambda session: session.scalars(
            text("SELECT attempts FROM procrastinate_jobs ORDER BY attempts")
        ),
    )
    assert list(attempts) == [1] * (len(ids) - 1) + [2]


def test_until_done_a_worker_without_jobs_returns_at_once(migrated: Settings) -> None:
    start = time.monotonic()

    run_until_done(migrated, FakeParser())

    # It checks before it waits.
    assert time.monotonic() - start < queue.DONE_CHECK_SECONDS


def test_a_job_whose_worker_died_is_queued_again(
    settings_with_archive: Settings, ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue, "DONE_CHECK_SECONDS", 0.2)
    # As a killed worker leaves it: running, with no worker that sends heartbeats.
    in_transaction(
        settings_with_archive,
        lambda session: session.execute(
            text(
                "UPDATE procrastinate_jobs SET status = 'doing'"
                " WHERE id = (SELECT min(id) FROM procrastinate_jobs)"
            )
        ),
    )

    # Without the retry, the worker would wait for that job for ever.
    run_until_done(settings_with_archive, FakeParser(), timeout=15)

    assert statuses(settings_with_archive) == dict.fromkeys(ids, "processed")
