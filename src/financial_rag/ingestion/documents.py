"""What the importer and the pipeline share about a document: its status and its hash."""

import hashlib
from pathlib import Path

# The documents.status values.
# Found by the importer, and waiting to be processed.
REGISTERED = "registered"
# An older version: its path now holds different content.
SUPERSEDED = "superseded"
# Its content is nowhere in the archive any more.
MISSING = "missing"
# Every pipeline stage ran.
PROCESSED = "processed"
# The file at its path no longer has the registered content; a person decides.
SOURCE_CHANGED = "source_changed"
# Processing raised an error on every attempt; documents.error says why.
FAILED = "failed"


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of the file, which it only reads."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
