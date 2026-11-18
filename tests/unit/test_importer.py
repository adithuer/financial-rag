import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from financial_rag.ingestion.documents import file_sha256
from financial_rag.ingestion.importer import FileInfo, scan_archive


def write(path: Path, content: bytes = b"%PDF-1.7") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_scan_finds_pdfs_in_subfolders_by_relative_path(tmp_path: Path) -> None:
    for name in ("a.pdf", "muster/2023/Bilanz.PDF", "notes.txt", "x.pdf.tmp"):
        write(tmp_path / name)

    assert set(scan_archive(tmp_path)) == {"a.pdf", "muster/2023/Bilanz.PDF"}


def test_scan_records_size_and_mtime_in_microseconds(tmp_path: Path) -> None:
    path = write(tmp_path / "a.pdf", b"12345")
    # 2026-11-18 12:00:00.123456789 UTC; the nanoseconds are dropped.
    mtime_ns = 1_795_003_200_123_456_789
    os.utime(path, ns=(mtime_ns, mtime_ns))

    assert scan_archive(tmp_path) == {
        "a.pdf": FileInfo(
            size=5, mtime=datetime(2026, 11, 18, 12, 0, 0, 123456, tzinfo=UTC)
        )
    }


def test_scan_of_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_archive(tmp_path / "missing")


def test_sha256_of_known_content(tmp_path: Path) -> None:
    path = write(tmp_path / "a.pdf", b"abc")

    assert file_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
