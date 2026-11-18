"""Alembic environment: runs the migrations over an async connection."""

import asyncio

from alembic import context
from sqlalchemy.engine import Connection

from financial_rag.db.migrate import include_name
from financial_rag.db.models import Base
from financial_rag.db.session import create_engine

settings = context.config.attributes.get("settings")
if settings is None:
    raise RuntimeError("Run migrations through `financial-rag db ...`, not `alembic`.")
if context.is_offline_mode():
    raise RuntimeError("Offline mode (--sql) is not supported.")


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    engine = create_engine(settings)
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


asyncio.run(run_async_migrations())
