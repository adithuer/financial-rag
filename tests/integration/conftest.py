"""A fresh Postgres container per test run, migrated from empty for each test."""

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from helpers import FIXTURES
from testcontainers.community.postgres import PostgresContainer

from financial_rag.config import DatabaseSettings, Settings
from financial_rag.db.migrate import alembic_config

# The image compose.yaml builds, so tests and development use the same one.
POSTGRES_DOCKERFILE = (
    Path(__file__).resolve().parents[2] / "deploy" / "docker" / "postgres.Dockerfile"
)


POSTGRES_TEST_IMAGE = "financial-rag-postgres:test"


@pytest.fixture(scope="session")
def postgres() -> Iterator[PostgresContainer]:
    # The docker CLI, not testcontainers' DockerImage: it uses the same builder
    # and cache as compose, and needs no credential helper for the public base
    # image (the Python SDK runs it, and WSL may be unable to). The image is
    # kept, so the next build comes from the cache.
    subprocess.run(
        [
            "docker",
            "build",
            "--quiet",
            "--file",
            str(POSTGRES_DOCKERFILE),
            "--tag",
            POSTGRES_TEST_IMAGE,
            str(POSTGRES_DOCKERFILE.parent),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with PostgresContainer(POSTGRES_TEST_IMAGE) as container:
        yield container


@pytest.fixture
def settings(postgres: PostgresContainer) -> Settings:
    """Settings that point at the container; init arguments win over config.yaml."""
    return Settings(
        database=DatabaseSettings(
            host=postgres.get_container_host_ip(),
            port=int(postgres.get_exposed_port(5432)),
        ),
        postgres_user=postgres.username,
        postgres_password=postgres.password,
        postgres_db=postgres.dbname,
    )


@pytest.fixture
def migrated(settings: Settings) -> Iterator[Settings]:
    """Upgrade to head before the test and back to an empty database after it."""
    config = alembic_config(settings)
    command.upgrade(config, "head")
    yield settings
    command.downgrade(config, "base")


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """A copy of the fixture PDFs; copy2 keeps their modification times."""
    root = tmp_path / "archive"
    root.mkdir()
    for pdf in FIXTURES.glob("*.pdf"):
        shutil.copy2(pdf, root)
    return root
