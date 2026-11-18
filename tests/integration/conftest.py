"""A fresh Postgres container per test run, migrated from empty for each test."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from alembic import command
from helpers import FIXTURES
from testcontainers.community.postgres import PostgresContainer

from financial_rag.config import DatabaseSettings, Settings
from financial_rag.db.migrate import alembic_config

COMPOSE_FILE = Path(__file__).resolve().parents[2] / "compose.yaml"


def postgres_image() -> str:
    """The image from compose.yaml, so tests and development use the same version."""
    compose = yaml.safe_load(COMPOSE_FILE.read_text())
    image: str = compose["services"]["postgres"]["image"]
    return image


@pytest.fixture(scope="session")
def postgres() -> Iterator[PostgresContainer]:
    with PostgresContainer(postgres_image()) as container:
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
