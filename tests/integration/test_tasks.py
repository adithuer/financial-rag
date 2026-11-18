"""process_document and mark_failed against a real Postgres, without the job queue."""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from helpers import in_transaction, statuses
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.config import Settings
from financial_rag.db.models import Document, ReviewItem
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.tasks import mark_failed, process_document

pytestmark = pytest.mark.integration


@pytest.fixture
def ids(migrated: Settings, archive: Path) -> dict[str, int]:
    """Import the fixture PDFs; file path -> document id."""

    async def work(session: AsyncSession) -> Any:
        await import_archive(session, archive)
        rows = await session.execute(select(Document.file_path, Document.id))
        return dict(rows.all())

    return in_transaction(migrated, work)


@pytest.fixture(autouse=True)
def info_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="financial_rag.ingestion.tasks")


def with_sessions(
    settings: Settings,
    work: Callable[[async_sessionmaker[AsyncSession]], Awaitable[None]],
) -> None:
    """Run work with a session factory, as the worker passes one to each job."""

    async def main() -> None:
        engine = create_engine(settings)
        try:
            await work(create_sessionmaker(engine))
        finally:
            await engine.dispose()

    asyncio.run(main())


def process(settings: Settings, archive: Path, document_id: int) -> None:
    with_sessions(
        settings, lambda sessions: process_document(sessions, archive, document_id)
    )


def mark(settings: Settings, document_id: int, error: Exception) -> None:
    with_sessions(settings, lambda sessions: mark_failed(sessions, document_id, error))


def status_and_error(settings: Settings, document_id: int) -> tuple[str, str | None]:
    async def read(session: AsyncSession) -> Any:
        document = await session.get_one(Document, document_id)
        return document.status, document.error

    return in_transaction(settings, read)


def set_status(settings: Settings, document_id: int, status: str) -> None:
    async def write(session: AsyncSession) -> None:
        await session.execute(
            update(Document).where(Document.id == document_id).values(status=status)
        )

    in_transaction(settings, write)


def review_items(settings: Settings) -> list[tuple[Any, ...]]:
    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                ReviewItem.document_id,
                ReviewItem.check_name,
                ReviewItem.details,
                ReviewItem.status,
            )
        )
        return [tuple(row) for row in rows]

    return in_transaction(settings, read)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_registered_document_becomes_processed(
    migrated: Settings,
    archive: Path,
    ids: dict[str, int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = ids["de_basic.pdf"]
    before = statuses(migrated)

    process(migrated, archive, document_id)

    assert statuses(migrated) == {**before, document_id: "processed"}
    assert f"Processed document {document_id}" in caplog.messages
    assert review_items(migrated) == []


def test_processing_twice_changes_nothing(
    migrated: Settings,
    archive: Path,
    ids: dict[str, int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = ids["de_basic.pdf"]
    process(migrated, archive, document_id)
    after_first = statuses(migrated)

    process(migrated, archive, document_id)

    assert statuses(migrated) == after_first
    assert caplog.messages.count(f"Processed document {document_id}") == 1
    assert f"Skipped document {document_id}: status is processed" in caplog.messages


@pytest.mark.parametrize("status", ["superseded", "missing"])
def test_document_no_longer_current_is_skipped(
    migrated: Settings, archive: Path, ids: dict[str, int], status: str
) -> None:
    document_id = ids["de_basic.pdf"]
    set_status(migrated, document_id, status)

    process(migrated, archive, document_id)

    assert statuses(migrated)[document_id] == status


def test_changed_file_goes_to_review_instead_of_processing(
    migrated: Settings,
    archive: Path,
    ids: dict[str, int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = ids["de_basic.pdf"]
    path = archive / "de_basic.pdf"
    registered = sha256(path)
    path.write_bytes(path.read_bytes() + b"\n% corrected\n")

    process(migrated, archive, document_id)

    assert statuses(migrated)[document_id] == "source_changed"
    assert review_items(migrated) == [
        (
            document_id,
            "source_changed",
            {
                "file_path": "de_basic.pdf",
                "registered_sha256": registered,
                "current_sha256": sha256(path),
            },
            "open",
        )
    ]
    assert f"Processed document {document_id}" not in caplog.messages


def test_missing_file_raises_and_changes_nothing(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    before = statuses(migrated)
    (archive / "de_basic.pdf").unlink()

    with pytest.raises(FileNotFoundError):
        process(migrated, archive, document_id)

    assert statuses(migrated) == before
    assert review_items(migrated) == []


def test_mark_failed_records_status_and_error(
    migrated: Settings, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]

    mark(migrated, document_id, FileNotFoundError("de_basic.pdf"))

    assert status_and_error(migrated, document_id) == (
        "failed",
        "FileNotFoundError: de_basic.pdf",
    )


def test_mark_failed_keeps_a_document_that_is_no_longer_current(
    migrated: Settings, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    set_status(migrated, document_id, "missing")

    mark(migrated, document_id, FileNotFoundError("de_basic.pdf"))

    assert status_and_error(migrated, document_id) == ("missing", None)
