"""Importing the fixture PDFs with their metadata CSV into a real Postgres."""

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from helpers import FIXTURES, in_transaction, jobs
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import EMBEDDING_DIM, Chunk, Company, Document
from financial_rag.ingestion.documents import MISSING, SUPERSEDED
from financial_rag.ingestion.importer import ImportResult, import_archive
from financial_rag.ingestion.metadata import (
    DocumentMetadata,
    count_without_company,
    read_metadata,
)

pytestmark = pytest.mark.integration

METADATA = read_metadata(FIXTURES.parent / "metadata.csv")
FIXTURE_COUNT = len(list(FIXTURES.glob("*.pdf")))


def run_import(
    settings: Settings,
    root: Path,
    metadata: Mapping[str, DocumentMetadata] | None = METADATA,
) -> ImportResult:
    return in_transaction(
        settings, lambda session: import_archive(session, root, metadata)
    )


class Stored(NamedTuple):
    company: str | None
    title: str | None
    report_year: int | None
    doc_type: str | None


def stored(settings: Settings) -> dict[str, Stored]:
    """file_path -> what the database holds about the current document there."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                Document.file_path,
                Company.name,
                Document.title,
                Document.report_year,
                Document.doc_type,
            )
            .outerjoin(Company, Company.id == Document.company_id)
            .where(Document.status.not_in((SUPERSEDED, MISSING)))
        )
        return {path: Stored(*rest) for path, *rest in rows}

    return in_transaction(settings, read)


def expected() -> dict[str, Stored]:
    """What metadata.csv says about each fixture; nothing for one without a row."""
    rows = {
        path: Stored(row.company, row.title, row.report_year, row.doc_type)
        for path, row in METADATA.items()
    }
    return {
        pdf.name: rows.get(pdf.name, Stored(None, None, None, None))
        for pdf in FIXTURES.glob("*.pdf")
    }


def companies(settings: Settings) -> dict[str, int]:
    async def read(session: AsyncSession) -> Any:
        return dict((await session.execute(select(Company.name, Company.id))).all())

    return in_transaction(settings, read)


def without_company(settings: Settings) -> int:
    return in_transaction(settings, count_without_company)


def test_every_document_gets_its_metadata(migrated: Settings, archive: Path) -> None:
    result = run_import(migrated, archive)

    assert result == ImportResult(
        registered=FIXTURE_COUNT, hashed=FIXTURE_COUNT, with_metadata=len(METADATA)
    )
    assert stored(migrated) == expected()
    # Muster AG has two documents, but one row.
    assert sorted(companies(migrated)) == sorted(
        {row.company for row in METADATA.values()}
    )
    # de_not_financial has no row.
    assert "de_not_financial.pdf" not in METADATA
    assert without_company(migrated) == FIXTURE_COUNT - len(METADATA) == 1


def test_a_job_sees_its_documents_metadata(migrated: Settings, archive: Path) -> None:
    """Jobs and metadata are committed together, so a worker never sees one alone."""
    run_import(migrated, archive)
    queued = [document_id for _, document_id in jobs(migrated)]

    async def read(session: AsyncSession) -> Any:
        # What a worker reads when it starts the job.
        return {
            document.file_path: document.company_id
            for document in [
                await session.get_one(Document, document_id) for document_id in queued
            ]
        }

    seen = in_transaction(migrated, read)
    assert len(queued) == FIXTURE_COUNT
    assert {path for path, company in seen.items() if company is not None} == set(
        METADATA
    )


def test_rows_that_disagree_save_nothing(migrated: Settings, archive: Path) -> None:
    shutil.copy2(archive / "de_basic.pdf", archive / "copy.pdf")
    metadata = METADATA | {"copy.pdf": DocumentMetadata(company="Andere AG")}

    with pytest.raises(ValueError, match=r"same content:\ncopy.pdf, de_basic.pdf"):
        run_import(migrated, archive, metadata)

    assert stored(migrated) == {}
    assert jobs(migrated) == []
    assert companies(migrated) == {}


def test_two_annual_reports_of_a_company_and_year_save_nothing(
    migrated: Settings, archive: Path
) -> None:
    # de_basic.pdf is Muster AG's annual report for 2024; this is another PDF.
    metadata = METADATA | {
        "de_negative.pdf": DocumentMetadata(
            company="Muster AG", report_year=2024, doc_type="annual"
        )
    }

    with pytest.raises(
        ValueError,
        match=r"annual report for a company and year:\n"
        r"Muster AG 2024: de_basic.pdf, de_negative.pdf",
    ):
        run_import(migrated, archive, metadata)

    assert stored(migrated) == {}
    assert jobs(migrated) == []
    assert companies(migrated) == {}


def test_rows_that_agree_for_identical_files(migrated: Settings, archive: Path) -> None:
    shutil.copy2(archive / "de_basic.pdf", archive / "copy.pdf")
    metadata = METADATA | {"copy.pdf": METADATA["de_basic.pdf"]}

    result = run_import(migrated, archive, metadata)

    assert result.duplicates == 1
    assert result.with_metadata == len(METADATA)
    # A new document takes the first of its paths.
    want = expected()
    want["copy.pdf"] = want.pop("de_basic.pdf")
    assert stored(migrated) == want


def test_importing_twice_changes_nothing(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)
    ids = companies(migrated)

    second = run_import(migrated, archive)

    assert second == ImportResult(unchanged=FIXTURE_COUNT, with_metadata=len(METADATA))
    assert companies(migrated) == ids
    assert stored(migrated) == expected()


def test_changed_row_replaces_the_metadata(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)
    changed = METADATA | {
        "de_basic.pdf": DocumentMetadata(company="Muster Holding AG", report_year=2025)
    }

    run_import(migrated, archive, changed)

    # The empty title and doc_type clear the stored ones.
    assert stored(migrated) == expected() | {
        "de_basic.pdf": Stored("Muster Holding AG", None, 2025, None)
    }


def add_chunks(settings: Settings, file_paths: list[str]) -> None:
    """Two chunks for each document, with its company, as the worker stores them."""

    async def write(session: AsyncSession) -> None:
        documents = await session.scalars(
            select(Document).where(Document.file_path.in_(file_paths))
        )
        session.add_all(
            Chunk(
                document_id=document.id,
                company_id=document.company_id,
                position=position,
                kind="text",
                page=1,
                page_to=1,
                table_index=None,
                searchable=True,
                context="",
                text="Text",
                embedding=[0.0] * EMBEDDING_DIM,
            )
            for document in documents
            for position in range(2)
        )

    in_transaction(settings, write)


def chunk_companies(settings: Settings) -> dict[str, list[str | None]]:
    """file_path -> the company of each of its document's chunks."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(Document.file_path, Company.name)
            .join(Chunk, Chunk.document_id == Document.id)
            .outerjoin(Company, Company.id == Chunk.company_id)
            .order_by(Document.file_path, Chunk.position)
        )
        companies: dict[str, list[str | None]] = {}
        for path, name in rows:
            companies.setdefault(path, []).append(name)
        return companies

    return in_transaction(settings, read)


def test_a_changed_company_is_copied_to_the_chunks(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive)
    add_chunks(migrated, ["de_basic.pdf", "en_group.pdf"])
    before = chunk_companies(migrated)
    changed = METADATA | {"de_basic.pdf": DocumentMetadata(company="Muster Holding AG")}

    run_import(migrated, archive, changed)

    assert chunk_companies(migrated) == before | {
        "de_basic.pdf": ["Muster Holding AG", "Muster Holding AG"]
    }
    assert before["de_basic.pdf"] == [METADATA["de_basic.pdf"].company] * 2


def test_import_without_metadata_keeps_it(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)

    result = run_import(migrated, archive, None)

    assert result == ImportResult(unchanged=FIXTURE_COUNT)
    assert stored(migrated) == expected()


def test_registered_documents_get_metadata_without_a_new_job(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive, None)
    assert without_company(migrated) == FIXTURE_COUNT

    result = run_import(migrated, archive)

    assert result == ImportResult(unchanged=FIXTURE_COUNT, with_metadata=len(METADATA))
    assert stored(migrated) == expected()
    assert len(jobs(migrated)) == FIXTURE_COUNT


def test_row_without_a_file_is_counted(migrated: Settings, archive: Path) -> None:
    metadata = METADATA | {"gone.pdf": DocumentMetadata(company="Weg AG")}

    result = run_import(migrated, archive, metadata)

    assert result.metadata_rows_without_file == 1
    assert stored(migrated) == expected()
    # Only the companies of rows that reached a document.
    assert "Weg AG" not in companies(migrated)


def test_missing_document_isnt_counted_without_company(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive)
    (archive / "de_not_financial.pdf").unlink()

    run_import(migrated, archive)

    assert without_company(migrated) == 0
