"""process_document and mark_failed against a real Postgres, without the job queue."""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pytest
from helpers import (
    FIXTURES,
    FakeParser,
    FakeTei,
    in_transaction,
    report,
    statuses,
)
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.config import ChunkingSettings, ContextField, Settings
from financial_rag.db.models import Chunk, Company, Document, ReviewItem
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion import tasks
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.metadata import DocumentMetadata, read_metadata
from financial_rag.ingestion.parsing.model import ParsedDocument
from financial_rag.ingestion.tasks import mark_failed, process_document

pytestmark = pytest.mark.integration

METADATA = read_metadata(FIXTURES.parent / "metadata.csv")
WHOLE = ChunkingSettings(text_tokens=512, max_tokens=1024, tables="whole", context=[])
ROWS = WHOLE.model_copy(update={"tables": "rows"})


@pytest.fixture
def ids(migrated: Settings, archive: Path) -> dict[str, int]:
    """Import the fixture PDFs with their metadata; file path -> document id."""

    async def work(session: AsyncSession) -> Any:
        await import_archive(session, archive, METADATA)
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


def process(
    settings: Settings,
    archive: Path,
    document_id: int,
    parser: Any = None,
    tei: FakeTei | None = None,
    chunking: ChunkingSettings = WHOLE,
) -> None:
    parser = parser or FakeParser()
    tei = tei or FakeTei()

    async def work(sessions: async_sessionmaker[AsyncSession]) -> None:
        async with tei.client() as client:
            await process_document(
                sessions, archive, parser, chunking, client, document_id
            )

    with_sessions(settings, work)


class StoredChunk(NamedTuple):
    position: int
    kind: str
    searchable: bool
    company: str | None
    context: str
    text: str
    # The first value of its vector: FakeTei puts the text's number of words there.
    vector: float | None


def stored_chunks(settings: Settings) -> list[StoredChunk]:
    """Every stored chunk, by document and position."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                Chunk.position,
                Chunk.kind,
                Chunk.searchable,
                Company.name,
                Chunk.context,
                Chunk.text,
                Chunk.embedding,
            )
            .outerjoin(Company, Company.id == Chunk.company_id)
            .order_by(Chunk.document_id, Chunk.position)
        )
        return [
            StoredChunk(*rest, None if vector is None else float(vector[0]))
            for *rest, vector in rows
        ]

    return in_transaction(settings, read)


def parser_version(settings: Settings, document_id: int) -> str | None:
    async def read(session: AsyncSession) -> Any:
        return (await session.get_one(Document, document_id)).parser_version

    return in_transaction(settings, read)


def mark(settings: Settings, document_id: int, error: Exception) -> None:
    with_sessions(settings, lambda sessions: mark_failed(sessions, document_id, error))


def status_and_error(settings: Settings, document_id: int) -> tuple[str, str | None]:
    async def read(session: AsyncSession) -> Any:
        document = await session.get_one(Document, document_id)
        return document.status, document.error

    return in_transaction(settings, read)


def set_status(settings: Settings, document_id: int, status: str) -> None:
    async def write(session: AsyncSession) -> None:
        # Fails instead of waiting for a lock that is never released.
        await session.execute(text("SET LOCAL lock_timeout = '2s'"))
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
    parser = FakeParser()

    process(migrated, archive, document_id, parser)

    assert parser.parsed == [(archive / "de_basic.pdf").read_bytes()]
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
    parser = FakeParser()

    process(migrated, archive, document_id, parser)

    assert parser.parsed == []
    assert statuses(migrated) == after_first
    assert caplog.messages.count(f"Processed document {document_id}") == 1
    assert f"Skipped document {document_id}: status is processed" in caplog.messages


@pytest.mark.parametrize("status", ["superseded", "missing"])
def test_document_no_longer_current_is_skipped(
    migrated: Settings, archive: Path, ids: dict[str, int], status: str
) -> None:
    document_id = ids["de_basic.pdf"]
    set_status(migrated, document_id, status)
    parser = FakeParser()

    process(migrated, archive, document_id, parser)

    assert parser.parsed == []
    assert statuses(migrated)[document_id] == status


def test_status_changed_while_parsing_is_kept(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]

    class SupersededWhileParsing(FakeParser):
        def parse(self, pdf: bytes) -> ParsedDocument:
            # From a second connection; fails if process_document holds the lock.
            set_status(migrated, document_id, "superseded")
            return super().parse(pdf)

    parser = SupersededWhileParsing()
    process(migrated, archive, document_id, parser)

    assert len(parser.parsed) == 1
    assert statuses(migrated)[document_id] == "superseded"


def test_failed_parse_raises_and_changes_nothing(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    before = statuses(migrated)

    class FailingParser(FakeParser):
        def parse(self, pdf: bytes) -> ParsedDocument:
            raise ValueError("not a readable PDF")

    with pytest.raises(ValueError, match="not a readable PDF"):
        process(migrated, archive, ids["de_basic.pdf"], FailingParser())

    assert statuses(migrated) == before
    assert review_items(migrated) == []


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
    parser = FakeParser()

    process(migrated, archive, document_id, parser)

    assert parser.parsed == []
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


def test_file_moved_before_it_is_read_is_retried_at_its_new_path(
    migrated: Settings,
    archive: Path,
    ids: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An import moves the document after its path was read from the database."""
    document_id = ids["de_basic.pdf"]
    content = (archive / "de_basic.pdf").read_bytes()
    read = tasks._read

    def import_first(path: Path) -> tuple[bytes, str]:
        (archive / "de_basic.pdf").rename(archive / "moved.pdf")
        (archive / "de_basic.pdf").write_bytes(b"%PDF-1.7 another document")
        in_transaction(migrated, lambda session: import_archive(session, archive))
        return read(path)

    monkeypatch.setattr(tasks, "_read", import_first)
    with pytest.raises(RuntimeError, match="de_basic.pdf moved to moved.pdf"):
        process(migrated, archive, document_id)
    assert statuses(migrated)[document_id] == "registered"
    assert review_items(migrated) == []

    monkeypatch.setattr(tasks, "_read", read)
    parser = FakeParser()
    process(migrated, archive, document_id, parser)
    assert parser.parsed == [content]
    assert statuses(migrated)[document_id] == "processed"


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


def words(text: str) -> float:
    return float(len(text.split()))


def test_chunks_are_stored_with_their_vectors_and_company(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    tei = FakeTei()

    process(migrated, archive, document_id, FakeParser(report(2)), tei)

    chunks = stored_chunks(migrated)
    assert [(c.position, c.kind, c.searchable) for c in chunks] == [
        (0, "text", True),
        (1, "text", True),
        (2, "table", True),
    ]
    assert chunks[0].text == "Note 0\n\nRevenue grew in segment 0."
    assert {c.company for c in chunks} == {"Muster AG"}
    # Each chunk has the vector of its own text.
    assert [c.vector for c in chunks] == [words(c.text) for c in chunks]
    assert tei.embedded == [[c.text for c in chunks]]
    assert statuses(migrated)[document_id] == "processed"
    assert parser_version(migrated, document_id) == "1"


def test_in_row_mode_the_whole_table_gets_no_vector(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    tei = FakeTei()

    process(migrated, archive, document_id, FakeParser(report(1)), tei, ROWS)

    chunks = stored_chunks(migrated)
    assert [(c.kind, c.searchable) for c in chunks] == [
        ("text", True),
        ("table", False),
        ("row", True),
        ("row", True),
    ]
    assert [c.vector for c in chunks] == [
        words(c.text) if c.searchable else None for c in chunks
    ]
    assert tei.embedded == [[c.text for c in chunks if c.searchable]]


def test_an_error_while_embedding_keeps_the_old_chunks(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    process(migrated, archive, document_id, FakeParser(report(2)))
    before = stored_chunks(migrated)
    set_status(migrated, document_id, "registered")
    # 40 sections and a table: 41 chunks, embedded in two requests.
    tei = FakeTei(fail_at=2)

    with pytest.raises(httpx.HTTPStatusError, match="fake failure"):
        process(migrated, archive, document_id, FakeParser(report(40)), tei)

    assert [len(texts) for texts in tei.embedded] == [32, 9]
    # Nothing of the first request's 32 vectors was stored.
    assert stored_chunks(migrated) == before
    assert statuses(migrated)[document_id] == "registered"


def test_an_import_while_embedding_keeps_its_status_change(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]

    def import_changed_file() -> None:
        (archive / "de_basic.pdf").write_bytes(b"%PDF-1.7 corrected")
        in_transaction(migrated, lambda session: import_archive(session, archive))

    tei = FakeTei(while_embedding=import_changed_file)
    process(migrated, archive, document_id, FakeParser(report(2)), tei)

    assert len(tei.embedded) == 1
    assert statuses(migrated)[document_id] == "superseded"
    assert stored_chunks(migrated) == []


def test_a_company_changed_while_embedding_reaches_the_chunks(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    changed = METADATA | {"de_basic.pdf": DocumentMetadata(company="Muster Holding AG")}

    def import_new_company() -> None:
        in_transaction(
            migrated, lambda session: import_archive(session, archive, changed)
        )

    tei = FakeTei(while_embedding=import_new_company)
    process(migrated, archive, document_id, FakeParser(report(2)), tei)

    assert statuses(migrated)[document_id] == "processed"
    assert {c.company for c in stored_chunks(migrated)} == {"Muster Holding AG"}


def test_context_lines_are_stored_and_embedded(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    tei = FakeTei()
    every_field = WHOLE.model_copy(update={"context": ["company", "year", "heading"]})

    process(migrated, archive, document_id, FakeParser(report(2)), tei, every_field)

    chunks = stored_chunks(migrated)
    lines = "Company: Muster AG\nYear: 2024\nSection: Note {}"
    # The table comes after Note 1.
    assert [c.context for c in chunks] == [
        lines.format(0),
        lines.format(1),
        lines.format(1),
    ]
    assert all(c.text.startswith(c.context + "\n\n") for c in chunks)
    assert tei.embedded == [[c.text for c in chunks]]


@pytest.mark.parametrize(
    ("field", "row", "line"),
    [
        (
            "company",
            DocumentMetadata(company="Muster Holding AG"),
            "Company: Muster Holding AG",
        ),
        (
            "year",
            DocumentMetadata(company="Muster AG", report_year=2025),
            "Year: 2025",
        ),
    ],
)
def test_a_context_value_changed_while_embedding_makes_the_job_retry(
    migrated: Settings,
    archive: Path,
    ids: dict[str, int],
    field: ContextField,
    row: DocumentMetadata,
    line: str,
) -> None:
    document_id = ids["de_basic.pdf"]
    chunking = WHOLE.model_copy(update={"context": [field]})

    def import_change() -> None:
        changed = METADATA | {"de_basic.pdf": row}
        in_transaction(
            migrated, lambda session: import_archive(session, archive, changed)
        )

    tei = FakeTei(while_embedding=import_change)
    with pytest.raises(RuntimeError, match="changed meanwhile"):
        process(migrated, archive, document_id, FakeParser(report(2)), tei, chunking)

    assert statuses(migrated)[document_id] == "registered"
    assert stored_chunks(migrated) == []

    # The retry writes the new value.
    process(migrated, archive, document_id, FakeParser(report(2)), chunking=chunking)
    assert {c.context for c in stored_chunks(migrated)} == {line}


def test_a_change_to_a_value_no_line_shows_doesnt_stop_the_document(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    # Only the company changes: a row without the year would clear it.
    row = DocumentMetadata(company="Muster Holding AG", report_year=2024)
    changed = METADATA | {"de_basic.pdf": row}

    def import_new_company() -> None:
        in_transaction(
            migrated, lambda session: import_archive(session, archive, changed)
        )

    tei = FakeTei(while_embedding=import_new_company)
    only_year = WHOLE.model_copy(update={"context": ["year"]})
    process(migrated, archive, document_id, FakeParser(report(2)), tei, only_year)

    assert statuses(migrated)[document_id] == "processed"
    assert {c.company for c in stored_chunks(migrated)} == {"Muster Holding AG"}


def test_processing_again_replaces_the_chunks(
    migrated: Settings, archive: Path, ids: dict[str, int]
) -> None:
    document_id = ids["de_basic.pdf"]
    process(migrated, archive, document_id, FakeParser(report(3)))
    assert len(stored_chunks(migrated)) == 4
    set_status(migrated, document_id, "registered")

    process(migrated, archive, document_id, FakeParser(report(1)))

    chunks = stored_chunks(migrated)
    assert [(c.position, c.kind) for c in chunks] == [(0, "text"), (1, "table")]
    assert statuses(migrated)[document_id] == "processed"
