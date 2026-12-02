"""Async database engine and sessions."""

from sqlalchemy import URL, text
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


async def create_database(settings: Settings) -> bool:
    """Create the database postgres_db names; False if it already existed."""
    # CREATE DATABASE needs a connection to another database, here the
    # maintenance database every server has, and can't run in a transaction.
    maintenance = database_url(settings).set(database="postgres")
    engine = create_async_engine(maintenance, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as connection:
            exists = await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": settings.postgres_db},
            )
            if exists:
                return False
            quote = connection.dialect.identifier_preparer.quote_identifier
            await connection.execute(
                text(f"CREATE DATABASE {quote(settings.postgres_db)}")
            )
            return True
    finally:
        await engine.dispose()
