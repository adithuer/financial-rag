"""`financial-rag db create` against a real Postgres."""

import asyncio

import pytest
from sqlalchemy import text

from financial_rag.config import Settings
from financial_rag.db.session import create_database, create_engine

pytestmark = pytest.mark.integration


async def current_database(settings: Settings) -> str | None:
    engine = create_engine(settings)
    try:
        async with engine.connect() as connection:
            name: str | None = await connection.scalar(
                text("SELECT current_database()")
            )
            return name
    finally:
        await engine.dispose()


def test_create_database_creates_it_once(settings: Settings) -> None:
    # A hyphen and a capital letter only survive when the name is quoted.
    target = settings.model_copy(update={"postgres_db": "eval-Test"})

    assert asyncio.run(create_database(target)) is True
    assert asyncio.run(create_database(target)) is False
    assert asyncio.run(current_database(target)) == "eval-Test"
