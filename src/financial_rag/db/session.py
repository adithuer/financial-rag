"""Async database engine and sessions."""

from sqlalchemy import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from financial_rag.config import Settings


def database_url(settings: Settings) -> URL:
    """Connection URL for psycopg 3; URL.create escapes special characters."""
    return URL.create(
        "postgresql+psycopg",
        username=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        host=settings.database.host,
        port=settings.database.port,
        database=settings.postgres_db,
    )


def create_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(database_url(settings))


def create_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # Keep loaded objects readable after commit: async can't reload them on access.
    return async_sessionmaker(engine, expire_on_commit=False)
