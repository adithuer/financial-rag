"""Importer: registers and queues the PDFs under ARCHIVE_ROOT, which it only ever reads."""

import asyncio
import logging
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Chunk, Document
from financial_rag.ingestion.documents import (
    MISSING,
    REGISTERED,
    SUPERSEDED,
    file_sha256,
)
from financial_rag.ingestion.metadata import ANNUAL, DocumentMetadata, company_ids
from financial_rag.ingestion.queue import enqueue

logger = logging.getLogger(__name__)

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class FileInfo:
    size: int
    # UTC, truncated to microseconds like timestamptz, so it compares exactly
    # with documents.file_mtime.
    mtime: datetime


def _raise(error: OSError) -> None:
    raise error


def scan_archive(root: Path) -> dict[str, FileInfo]:
    """Every PDF under root, keyed by its path relative to root, with "/"."""
    files: dict[str, FileInfo] = {}
    # Raise instead of skipping: a missing mount or an unreadable folder must
    # not look like deleted files.
    for folder, _, names in root.walk(on_error=_raise):
        for name in names:
            path = folder / name
            if path.suffix.lower() != ".pdf":
                continue
            stat = path.stat()
            mtime = EPOCH + timedelta(microseconds=stat.st_mtime_ns // 1000)
            files[path.relative_to(root).as_posix()] = FileInfo(stat.st_size, mtime)
    return files


@dataclass(frozen=True)
class ImportResult:
    # New documents.
    registered: int = 0
    # Known content at the same path.
    unchanged: int = 0
    # Known content at a new path; only the path changed.
    moved: int = 0
    # Missing or superseded documents whose content is back.
    restored: int = 0
    # Documents whose path now holds different content.
    superseded: int = 0
    # Documents whose content is gone.
    missing: int = 0
    # Further paths with the same content as a document; not registered.
    duplicates: int = 0
    # Files read in full; the others kept their stored hash.
    hashed: int = 0
    # Documents whose company, title and report year were set from the metadata.
    with_metadata: int = 0
    # Metadata rows whose file_path is no PDF under root.
    metadata_rows_without_file: int = 0


async def import_archive(
    session: AsyncSession,
    root: Path,
    metadata: Mapping[str, DocumentMetadata] | None = None,
) -> ImportResult:
    """Bring documents in line with the PDFs under root; never commits.

    A document is its content (the hash): it follows its file when the file
    moves, and a path with new content gets a new document. Every rule looks at
    the whole scan, so the order in which files are found doesn't matter. Each
    new or restored document gets a job, in the same transaction.

    metadata maps file paths to the metadata of the PDF there. It is saved in
    the same transaction, before the jobs, so no job sees a document without
    it. A document without a row keeps what it has. A changed company is
    copied to the document's chunks too. Raises ValueError, before anything is
    flushed, if rows for files with the same content disagree.
    """
    metadata = metadata or {}
    files = await asyncio.to_thread(scan_archive, root)
    documents = list(await session.scalars(select(Document)))
    by_hash = {document.sha256: document for document in documents}
    # Only current documents are expected at their path.
    by_path = {
        document.file_path: document
        for document in documents
        if document.status not in (SUPERSEDED, MISSING)
    }
    counts: Counter[str] = Counter()
    # Registered or restored in this run: each one is processed (again).
    to_process: list[Document] = []
    # Stored documents whose company this run changes; their chunks follow.
    company_changed: list[Document] = []

    # Hash only files whose path, size or modification time changed.
    hashes: dict[str, str] = {}
    for path, info in files.items():
        known = by_path.get(path)
        if known and (known.file_size, known.file_mtime) == (info.size, info.mtime):
            hashes[path] = known.sha256
        else:
            hashes[path] = await asyncio.to_thread(file_sha256, root / path)
            counts["hashed"] += 1

    paths_by_hash: dict[str, list[str]] = defaultdict(list)
    for path in sorted(hashes):
        paths_by_hash[hashes[path]].append(path)

    # Metadata for each content, from the rows of all its paths.
    rows_by_hash: dict[str, DocumentMetadata] = {}
    conflicts: list[str] = []
    for sha256, paths in paths_by_hash.items():
        rows = {metadata[path] for path in paths if path in metadata}
        if len(rows) > 1:
            conflicts.append(", ".join(path for path in paths if path in metadata))
        elif rows:
            rows_by_hash[sha256] = rows.pop()
    if conflicts:
        raise ValueError(
            "different metadata for files with the same content:\n"
            + "\n".join(conflicts)
        )
    # By content, so copies of one report don't count twice.
    annual: dict[tuple[str, int | None], list[str]] = defaultdict(list)
    for sha256, entry in rows_by_hash.items():
        if entry.doc_type == ANNUAL:
            annual[entry.company, entry.report_year].append(paths_by_hash[sha256][0])
    several = [
        f"{company} {year}: {', '.join(paths)}"
        for (company, year), paths in sorted(annual.items())
        if len(paths) > 1
    ]
    if several:
        raise ValueError(
            "more than one annual report for a company and year:\n" + "\n".join(several)
        )
    without_file = sorted(metadata.keys() - files.keys())
    if without_file:
        logger.warning(
            "No PDF for %d metadata rows: %s",
            len(without_file),
            ", ".join(without_file),
        )
        counts["metadata_rows_without_file"] = len(without_file)
    ids = await company_ids(session, {row.company for row in rows_by_hash.values()})

    # Content on disk.
    for sha256, paths in paths_by_hash.items():
        document = by_hash.get(sha256)
        if document is None:
            document = Document(sha256=sha256, file_path=paths[0], status=REGISTERED)
            session.add(document)
            to_process.append(document)
            counts["registered"] += 1
        elif document.status in (SUPERSEDED, MISSING):
            document.status = REGISTERED
            to_process.append(document)
            counts["restored"] += 1
        elif document.file_path in paths:
            counts["unchanged"] += 1
        else:
            counts["moved"] += 1
        # A known path wins over the first one, so copies don't swap it each run.
        if document.file_path not in paths:
            document.file_path = paths[0]
        info = files[document.file_path]
        document.file_size, document.file_mtime = info.size, info.mtime
        row = rows_by_hash.get(sha256)
        if row is not None:
            # A new document has no id and no chunks yet.
            if document.id is not None and document.company_id != ids[row.company]:
                company_changed.append(document)
            document.company_id = ids[row.company]
            document.title, document.report_year = row.title, row.report_year
            document.doc_type = row.doc_type
            counts["with_metadata"] += 1
        if len(paths) > 1:
            skipped = [path for path in paths if path != document.file_path]
            logger.warning(
                "Same content at several paths: kept %s, skipped %s",
                document.file_path,
                ", ".join(skipped),
            )
            counts["duplicates"] += len(skipped)

    # Content gone from the disk.
    for document in documents:
        if document.sha256 in paths_by_hash or document.status == SUPERSEDED:
            continue
        if document.file_path in files:
            document.status = SUPERSEDED
            counts["superseded"] += 1
        elif document.status != MISSING:
            document.status = MISSING
            counts["missing"] += 1

    # Gives new documents their ids; the jobs are committed with them.
    await session.flush()
    if company_changed:
        # Search filters chunks by their own copy of the company (step 16).
        await session.execute(
            update(Chunk)
            .where(Chunk.document_id == Document.id)
            .where(Document.id.in_([document.id for document in company_changed]))
            .values(company_id=Document.company_id)
            .execution_options(synchronize_session=False)
        )
    await enqueue(session, [document.id for document in to_process])
    return ImportResult(**counts)
