"""Step 9's "Done when": two worker processes process each document exactly once.

The workers run the real command, so they parse with Docling and its models
and embed with the running embeddings service.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from helpers import in_transaction, statuses
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.ingestion.importer import import_archive

pytestmark = [pytest.mark.integration, pytest.mark.docling, pytest.mark.tei]

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
# The console script of this environment, so the workers run the code under test.
WORKER_COMMAND = [str(Path(sys.executable).parent / "financial-rag"), "worker"]
# Each worker loads Docling's models first, which can take half a minute.
TIMEOUT_SECONDS = 120

type Worker = tuple[subprocess.Popen[bytes], Path]


def write_config(settings: Settings, archive: Path, folder: Path) -> Path:
    """The repository's config.yaml, pointed at the test database and folders."""
    config = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    config["logging"] = {"level": "info", "format": "json"}
    config["database"] = {
        "host": settings.database.host,
        "port": settings.database.port,
    }
    config["archive_root"] = str(archive)
    # Absolute, because the workers don't run in the repository.
    config["docling_models"] = str(settings.docling_models.resolve())
    config["parsed_root"] = str(folder / "parsed")
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def start_worker(env: dict[str, str], folder: Path, name: str) -> Worker:
    log = folder / f"{name}.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            WORKER_COMMAND,
            # No .env there, so only env and the config file apply.
            cwd=folder,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    return process, log


def wait_until(condition: Callable[[], bool], workers: list[Worker]) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not condition():
        for process, log in workers:
            if process.poll() is not None:
                raise AssertionError(
                    f"{log.name} exited with {process.returncode}:\n{log.read_text()}"
                )
        if time.monotonic() > deadline:
            raise TimeoutError(f"Not done after {TIMEOUT_SECONDS} s")
        time.sleep(0.2)


def registered_workers(settings: Settings) -> int:
    async def count(session: AsyncSession) -> Any:
        return await session.scalar(text("SELECT count(*) FROM procrastinate_workers"))

    return in_transaction(settings, count)


def processed_ids(log: Path) -> list[int]:
    """Document ids from the "Processed document <id>" lines of a JSON log."""
    messages = [
        json.loads(line)["message"]
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.startswith("{")
    ]
    prefix = "Processed document "
    return [int(m.removeprefix(prefix)) for m in messages if m.startswith(prefix)]


def test_two_workers_process_each_document_exactly_once(
    migrated: Settings, archive: Path, tmp_path: Path
) -> None:
    settings = migrated
    env = {
        **os.environ,
        "CONFIG_FILE": str(write_config(settings, archive, tmp_path)),
        "POSTGRES_USER": settings.postgres_user,
        "POSTGRES_PASSWORD": settings.postgres_password.get_secret_value(),
        "POSTGRES_DB": settings.postgres_db,
    }
    env.pop("LOGGING_LEVEL", None)

    workers = [start_worker(env, tmp_path, name) for name in ("worker-1", "worker-2")]
    try:
        # Both wait before any job exists, so both compete for every job.
        wait_until(lambda: registered_workers(settings) == 2, workers)
        in_transaction(settings, lambda session: import_archive(session, archive))
        wait_until(lambda: set(statuses(settings).values()) == {"processed"}, workers)
    finally:
        for process, _ in workers:
            process.terminate()  # SIGTERM: finish the running job, then exit
        for process, _ in workers:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                raise

    assert [process.returncode for process, _ in workers] == [0, 0]
    processed = sorted(id for _, log in workers for id in processed_ids(log))
    # Each id once: a document processed twice would appear twice.
    assert processed == sorted(statuses(settings))
    # Docling's output for each PDF, and no temporary file left behind.
    assert sorted(path.name for path in (tmp_path / "parsed").iterdir()) == sorted(
        f"{hashlib.sha256(pdf.read_bytes()).hexdigest()}.json.gz"
        for pdf in archive.iterdir()
    )
