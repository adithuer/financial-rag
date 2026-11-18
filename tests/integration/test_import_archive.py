"""Importing the fixture PDFs into a real Postgres."""

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from helpers import FIXTURES, in_transaction, jobs
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.ingestion.importer import ImportResult, import_archive

pytestmark = pytest.mark.integration

FIXTURE_COUNT = len(list(FIXTURES.glob("*.pdf")))


def run_import(settings: Settings, root: Path) -> ImportResult:
    return in_transaction(settings, lambda session: import_archive(session, root))


class Row(NamedTuple):
    id: int
    path: str
    status: str


def documents(settings: Settings) -> dict[str, Row]:
    """sha256 -> row; a superseded row and its successor share a path."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(Document.sha256, Document.id, Document.file_path, Document.status)
        )
        return {sha256: Row(*rest) for sha256, *rest in rows}

    return in_transaction(settings, read)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    """Every entry under root, folders too: size, mtime in ns, content hash."""
    return {
        entry.relative_to(root).as_posix(): (
            entry.stat().st_size,
            entry.stat().st_mtime_ns,
            sha256(entry) if entry.is_file() else "",
        )
        for entry in [root, *root.rglob("*")]
    }


def test_importing_twice_registers_each_pdf_once(
    migrated: Settings, archive: Path
) -> None:
    first = run_import(migrated, archive)
    second = run_import(migrated, archive)

    assert first == ImportResult(registered=FIXTURE_COUNT, hashed=FIXTURE_COUNT)
    assert second == ImportResult(unchanged=FIXTURE_COUNT)
    assert {digest: row[1:] for digest, row in documents(migrated).items()} == {
        sha256(pdf): (pdf.name, "registered") for pdf in archive.glob("*.pdf")
    }


def test_touched_file_is_hashed_once_and_not_registered_again(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive)
    os.utime(archive / "de_basic.pdf")  # new modification time, same content

    touched = run_import(migrated, archive)
    after = run_import(migrated, archive)

    assert touched == ImportResult(unchanged=FIXTURE_COUNT, hashed=1)
    assert after == ImportResult(unchanged=FIXTURE_COUNT)
    assert len(documents(migrated)) == FIXTURE_COUNT


def test_renamed_file_only_gets_its_new_path(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)
    before = documents(migrated)
    (archive / "renamed").mkdir()
    new = (archive / "de_basic.pdf").rename(archive / "renamed" / "Bilanz 2023.pdf")

    result = run_import(migrated, archive)

    assert result == ImportResult(unchanged=FIXTURE_COUNT - 1, moved=1, hashed=1)
    digest = sha256(new)
    assert documents(migrated) == {
        **before,
        digest: before[digest]._replace(path="renamed/Bilanz 2023.pdf"),
    }


def test_replaced_file_supersedes_the_old_document(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive)
    path = archive / "de_basic.pdf"
    old = sha256(path)
    path.write_bytes(path.read_bytes() + b"\n% corrected\n")

    result = run_import(migrated, archive)

    assert result == ImportResult(
        registered=1, unchanged=FIXTURE_COUNT - 1, superseded=1, hashed=1
    )
    after = documents(migrated)
    assert len(after) == FIXTURE_COUNT + 1
    assert after[old][1:] == ("de_basic.pdf", "superseded")
    assert after[sha256(path)][1:] == ("de_basic.pdf", "registered")


def test_deleted_file_is_missing_until_it_comes_back(
    migrated: Settings, archive: Path, tmp_path: Path
) -> None:
    run_import(migrated, archive)
    path = archive / "de_basic.pdf"
    digest = sha256(path)
    outside = path.rename(tmp_path / "outside.pdf")

    deleted = run_import(migrated, archive)
    still_deleted = run_import(migrated, archive)
    status_while_deleted = documents(migrated)[digest].status
    outside.rename(path)
    back = run_import(migrated, archive)

    assert deleted == ImportResult(unchanged=FIXTURE_COUNT - 1, missing=1)
    assert still_deleted == ImportResult(unchanged=FIXTURE_COUNT - 1)
    assert status_while_deleted == "missing"
    assert back == ImportResult(unchanged=FIXTURE_COUNT - 1, restored=1, hashed=1)
    after = documents(migrated)
    assert after[digest][1:] == ("de_basic.pdf", "registered")
    assert len(after) == FIXTURE_COUNT


def test_swapped_names_are_two_moves(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)
    a, b = archive / "de_basic.pdf", archive / "de_prior_year.pdf"
    digest_a, digest_b = sha256(a), sha256(b)
    a.rename(archive / "swap.tmp")
    b.rename(a)
    (archive / "swap.tmp").rename(b)

    result = run_import(migrated, archive)

    assert result == ImportResult(unchanged=FIXTURE_COUNT - 2, moved=2, hashed=2)
    after = documents(migrated)
    assert (after[digest_a].path, after[digest_b].path) == (b.name, a.name)
    assert {row.status for row in after.values()} == {"registered"}


def test_copy_is_a_duplicate_and_the_document_keeps_its_path(
    migrated: Settings, archive: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run_import(migrated, archive)
    before = documents(migrated)
    # Sorts before "de_basic.pdf", so the stored path must win over the order.
    (archive / "a_copy").mkdir()
    shutil.copy2(archive / "de_basic.pdf", archive / "a_copy" / "de_basic.pdf")

    first = run_import(migrated, archive)
    second = run_import(migrated, archive)

    assert (
        first == second == ImportResult(unchanged=FIXTURE_COUNT, duplicates=1, hashed=1)
    )
    assert documents(migrated) == before
    assert "kept de_basic.pdf, skipped a_copy/de_basic.pdf" in caplog.text


def test_missing_archive_changes_nothing(
    migrated: Settings, archive: Path, tmp_path: Path
) -> None:
    run_import(migrated, archive)
    before = documents(migrated)

    with pytest.raises(FileNotFoundError):
        run_import(migrated, tmp_path / "not-mounted")

    assert documents(migrated) == before


def queued_ids(settings: Settings) -> list[int]:
    """Document id of every job, sorted; a document queued twice appears twice."""
    queued = jobs(settings)
    assert {task for task, _ in queued} <= {"process_document"}
    return [document_id for _, document_id in queued]


def test_each_new_document_is_queued_once(migrated: Settings, archive: Path) -> None:
    run_import(migrated, archive)
    (archive / "de_basic.pdf").rename(archive / "renamed.pdf")  # moved: no job
    run_import(migrated, archive)
    run_import(migrated, archive)

    ids = sorted(row.id for row in documents(migrated).values())
    assert len(ids) == FIXTURE_COUNT
    assert queued_ids(migrated) == ids


def test_replaced_file_queues_only_the_new_document(
    migrated: Settings, archive: Path
) -> None:
    run_import(migrated, archive)
    path = archive / "de_basic.pdf"
    path.write_bytes(path.read_bytes() + b"\n% corrected\n")

    run_import(migrated, archive)

    # The superseded document keeps its one job from the first import.
    ids = sorted(row.id for row in documents(migrated).values())
    assert len(ids) == FIXTURE_COUNT + 1
    assert queued_ids(migrated) == ids


def test_restored_document_is_queued_again(
    migrated: Settings, archive: Path, tmp_path: Path
) -> None:
    run_import(migrated, archive)
    path = archive / "de_basic.pdf"
    document_id = documents(migrated)[sha256(path)].id
    outside = path.rename(tmp_path / "outside.pdf")
    run_import(migrated, archive)  # missing: no job
    outside.rename(path)

    run_import(migrated, archive)  # restored

    queued = queued_ids(migrated)
    assert len(queued) == FIXTURE_COUNT + 1
    assert queued.count(document_id) == 2


def test_importer_never_writes_into_the_archive(
    migrated: Settings, archive: Path
) -> None:
    before = snapshot(archive)
    run_import(migrated, archive)
    assert snapshot(archive) == before

    (archive / "de_basic.pdf").rename(archive / "renamed.pdf")
    (archive / "de_negative.pdf").write_bytes(b"%PDF-1.7 replaced")
    (archive / "en_group.pdf").unlink()
    before = snapshot(archive)
    run_import(migrated, archive)
    assert snapshot(archive) == before
