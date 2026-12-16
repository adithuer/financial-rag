"""`at_head`, which `financial-rag db wait` checks, against a real Postgres."""

import asyncio

import pytest

from financial_rag.config import Settings
from financial_rag.db.migrate import at_head

pytestmark = pytest.mark.integration


def test_empty_database_is_not_at_head(settings: Settings) -> None:
    assert asyncio.run(at_head(settings)) is False


def test_migrated_database_is_at_head(migrated: Settings) -> None:
    assert asyncio.run(at_head(migrated)) is True
