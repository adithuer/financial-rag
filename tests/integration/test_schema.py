"""The first migration against a real Postgres with pgvector."""

import asyncio
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, delete, func, inspect, select, text

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config, include_name
from financial_rag.db.models import (
    EMBEDDING_DIM,
    Base,
    Chunk,
    Company,
    DocTable,
    Document,
    Fact,
)
from financial_rag.db.session import create_engine, create_sessionmaker

pytestmark = pytest.mark.integration

TABLES = {
    "companies",
    "documents",
    "doc_tables",
    "concepts",
    "facts",
    "concept_map",
    "chunks",
    "review_items",
    "request_log",
}
# Created by Procrastinate's schema.sql, not by our models.
QUEUE_TABLES = {
    "procrastinate_jobs",
    "procrastinate_events",
    "procrastinate_periodic_defers",
    "procrastinate_workers",
}


def run_sync[T](settings: Settings, function: Callable[[Connection], T]) -> T:
    """Run a sync inspection function on a connection of our async engine."""

    async def main() -> T:
        engine = create_engine(settings)
        async with engine.connect() as connection:
            result = await connection.run_sync(function)
        await engine.dispose()
        return result

    return asyncio.run(main())


def tables(connection: Connection) -> set[str]:
    return set(inspect(connection).get_table_names())


def extensions(connection: Connection) -> set[str]:
    return set(connection.scalars(text("SELECT extname FROM pg_extension")))


def queue_functions_and_types(connection: Connection) -> set[str]:
    return set(
        connection.scalars(
            text(
                "SELECT proname FROM pg_proc WHERE starts_with(proname, 'procrastinate_')"
                " UNION SELECT typname FROM pg_type"
                " WHERE starts_with(typname, 'procrastinate_')"
            )
        )
    )


def index_definitions(connection: Connection) -> dict[str, str]:
    rows = connection.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")
    )
    return {name: definition for name, definition in rows}


def schema_diff(connection: Connection) -> list[Any]:
    # The same filter as migrations/env.py, which hides the queue tables.
    context = MigrationContext.configure(
        connection, opts={"include_name": include_name}
    )
    return compare_metadata(context, Base.metadata)


def test_upgrade_creates_schema(migrated: Settings) -> None:
    assert run_sync(migrated, tables) == TABLES | QUEUE_TABLES | {"alembic_version"}
    assert {"vector", "pg_trgm"} <= run_sync(migrated, extensions)
    assert "procrastinate_defer_jobs_v1" in run_sync(
        migrated, queue_functions_and_types
    )

    indexes = run_sync(migrated, index_definitions)
    assert "USING gin (name gin_trgm_ops)" in indexes["ix_companies_name_trgm"]
    assert "(concept_id, period_end)" in indexes["ix_facts_concept_id_period_end"]


def test_models_and_migrations_agree(migrated: Settings) -> None:
    """A model change without a migration (or the reverse) fails here."""
    assert run_sync(migrated, schema_diff) == []


def test_downgrade_base_removes_everything(settings: Settings) -> None:
    config = alembic_config(settings)
    command.upgrade(config, "head")
    command.downgrade(config, "base")

    assert run_sync(settings, tables) == {"alembic_version"}
    assert not {"vector", "pg_trgm"} & run_sync(settings, extensions)
    assert run_sync(settings, queue_functions_and_types) == set()


async def round_trip(settings: Settings) -> None:
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    embedding = [i / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]

    async with sessions.begin() as session:
        company = Company(name="Muster AG")
        session.add(company)
        await session.flush()
        document = Document(
            sha256="0" * 64,
            file_path="muster/2023.pdf",
            file_size=181515,
            file_mtime=datetime(2026, 11, 6, 17, 48, 1, 123456, tzinfo=UTC),
            status="registered",
            company_id=company.id,
        )
        session.add(document)
        await session.flush()
        table = DocTable(
            document_id=document.id,
            table_type="balance_sheet",
            currency="CHF",
            scale=1000,
            page_from=4,
            page_to=5,
        )
        session.add(table)
        await session.flush()
        session.add_all(
            [
                Fact(
                    table_id=table.id,
                    row_label="Vorräte",
                    col_label="31.12.2023",
                    period_end=date(2023, 12, 31),
                    value=Decimal("1234500.50"),
                    row_index=1,
                    page=4,
                ),
                Chunk(
                    document_id=document.id,
                    page=6,
                    context="Muster AG, balance sheet, 2023",
                    text="Inventories are valued at cost.",
                    embedding=embedding,
                ),
            ]
        )

    async with sessions.begin() as session:
        # The server default '{}' arrives as an empty list.
        assert await session.scalar(select(Company.aliases)) == []
        stored = await session.scalar(select(Chunk.embedding))
        assert stored is not None
        assert [float(x) for x in stored] == pytest.approx(embedding)
        assert await session.scalar(select(Fact.value)) == Decimal("1234500.50")

        await session.execute(delete(Document).where(Document.id == document.id))

    async with sessions.begin() as session:
        for model in (DocTable, Fact, Chunk):
            count = await session.scalar(select(func.count()).select_from(model))
            assert count == 0, model.__tablename__

    await engine.dispose()


def test_round_trip_with_vector_and_cascade(migrated: Settings) -> None:
    asyncio.run(round_trip(migrated))
