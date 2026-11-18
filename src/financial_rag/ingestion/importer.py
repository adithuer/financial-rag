"""Importer: registers and queues the PDFs under ARCHIVE_ROOT, which it only ever reads."""

import asyncio
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Document
from financial_rag.ingestion.documents import (
    MISSING,
    REGISTERED,
    SUPERSEDED,
    file_sha256,
)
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


async def import_archive(session: AsyncSession, root: Path) -> ImportResult:
    """Bring documents in line with the PDFs under root; never commits.

    A document is its content (the hash): it follows its file when the file
    moves, and a path with new content gets a new document. Every rule looks at
    the whole scan, so the order in which files are found doesn't matter. Each
    new or restored document gets a job, in the same transaction.
    """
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
    await enqueue(session, [document.id for document in to_process])
    return ImportResult(**counts)
