"""queue_older against a real Postgres: which documents are queued again, and how."""

import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from helpers import FakeParser, FakeTei, in_transaction, jobs, report
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import ChunkingSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.reprocess import ReprocessResult, queue_older
from financial_rag.ingestion.tasks import process_document

pytestmark = pytest.mark.integration


@pytest.fixture
def ids(migrated: Settings, archive: Path) -> dict[str, int]:
    """Import the fixture PDFs, which queues them; file path -> document id."""

    async def work(session: AsyncSession) -> Any:
        await import_archive(session, archive)
        rows = await session.execute(select(Document.file_path, Document.id))
        return dict(rows.all())

    return in_transaction(migrated, work)


def set_state(
    settings: Settings,
    document_id: int,
    status: str,
    parser_version: str | None = None,
    error: str | None = None,
) -> None:
    async def write(session: AsyncSession) -> None:
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status=status, parser_version=parser_version, error=error)
        )

    in_transaction(settings, write)


def states(settings: Settings) -> dict[int, tuple[str, str | None, str | None]]:
    """Document id -> status, parser_version and error."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                Document.id, Document.status, Document.parser_version, Document.error
            )
        )
        return {id: tuple(rest) for id, *rest in rows}

    return in_transaction(settings, read)


def reprocess(settings: Settings, before: int) -> ReprocessResult:
    return in_transaction(settings, lambda session: queue_older(session, before))


def new_jobs(settings: Settings, before: list[tuple[str, int]]) -> list[int]:
    """The document ids of the jobs queued since `before` was read."""
    added = Counter(jobs(settings)) - Counter(before)
    return sorted(document_id for _, document_id in added.elements())


def chunk_count(settings: Settings, document_id: int) -> int:
    async def read(session: AsyncSession) -> Any:
        return await session.scalar(
            select(func.count()).where(Chunk.document_id == document_id)
        )

    return in_transaction(settings, read)


def test_a_step_10_document_is_queued_and_then_gets_chunks(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    # As step 10 left it: processed, without a version and without chunks.
    step_10 = ids["de_basic.pdf"]
    set_state(migrated, step_10, "processed")
    current = ids["en_group.pdf"]
    set_state(migrated, current, "processed", "1")
    before = states(migrated)
    queued_before = jobs(migrated)

    result = reprocess(migrated, before=1)

    assert result == ReprocessResult(processed=1, failed=0)
    assert new_jobs(migrated, queued_before) == [step_10]
    assert states(migrated) == before | {step_10: ("registered", None, None)}

    async def work() -> None:
        engine = create_engine(migrated)
        try:
            async with FakeTei().client() as tei:
                await process_document(
                    create_sessionmaker(engine),
                    archive,
                    FakeParser(report(2)),
                    ChunkingSettings(
                        text_tokens=512, max_tokens=1024, tables="whole", context=[]
                    ),
                    tei,
                    step_10,
                )
        finally:
            await engine.dispose()

    asyncio.run(work())
    assert states(migrated)[step_10] == ("processed", "1", None)
    assert chunk_count(migrated, step_10) == 3


def test_a_failed_document_is_queued_without_its_error(
    migrated: Settings, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    set_state(migrated, document_id, "failed", error="HTTPStatusError: TEI 500")
    queued_before = jobs(migrated)

    result = reprocess(migrated, before=1)

    assert result == ReprocessResult(processed=0, failed=1)
    assert new_jobs(migrated, queued_before) == [document_id]
    assert states(migrated)[document_id] == ("registered", None, None)


def test_a_current_document_is_queued_only_below_a_higher_version(
    migrated: Settings, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    set_state(migrated, document_id, "processed", "1")
    queued_before = jobs(migrated)

    assert reprocess(migrated, before=1) == ReprocessResult(processed=0, failed=0)
    assert states(migrated)[document_id] == ("processed", "1", None)

    # For example after a change to the chunking settings in step 17.
    assert reprocess(migrated, before=2) == ReprocessResult(processed=1, failed=0)
    assert new_jobs(migrated, queued_before) == [document_id]
    # The version stays until the worker writes the new one.
    assert states(migrated)[document_id] == ("registered", "1", None)


@pytest.mark.parametrize(
    "status", ["registered", "superseded", "missing", "source_changed"]
)
def test_other_statuses_are_left_alone(
    migrated: Settings, ids: dict[str, int], status: str
) -> None:
    document_id = ids["de_basic.pdf"]
    set_state(migrated, document_id, status)
    before = states(migrated)
    queued_before = jobs(migrated)

    # The import left every other document registered too.
    assert reprocess(migrated, before=1) == ReprocessResult(processed=0, failed=0)
    assert states(migrated) == before
    assert jobs(migrated) == queued_before


def test_a_rollback_queues_nothing(migrated: Settings, ids: dict[str, int]) -> None:
    document_id = ids["de_basic.pdf"]
    set_state(migrated, document_id, "processed")
    before = states(migrated)
    queued_before = jobs(migrated)

    class Rollback(Exception):
        pass

    async def queue_then_fail(session: AsyncSession) -> None:
        await queue_older(session, before=1)
        raise Rollback

    with pytest.raises(Rollback):
        in_transaction(migrated, queue_then_fail)

    assert states(migrated) == before
    assert jobs(migrated) == queued_before
