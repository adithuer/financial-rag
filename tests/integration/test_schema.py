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
from sqlalchemy.exc import IntegrityError

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config, include_name
from financial_rag.db.models import (
    BM25_INDEX,
    EMBEDDING_DIM,
    Base,
    Chunk,
    Company,
    CompanyAlias,
    DocTable,
    Document,
    Fact,
    RequestLog,
)
from financial_rag.db.session import create_engine, create_sessionmaker

pytestmark = pytest.mark.integration

TABLES = {
    "companies",
    "company_aliases",
    "documents",
    "doc_tables",
    "concepts",
    "facts",
    "concept_map",
    "chunks",
    "review_items",
    "request_log",
    "company_metrics",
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
    assert {"vector", "pg_trgm", "pg_textsearch"} <= run_sync(migrated, extensions)
    assert "procrastinate_defer_jobs_v1" in run_sync(
        migrated, queue_functions_and_types
    )

    indexes = run_sync(migrated, index_definitions)
    assert "(concept_id, period_end)" in indexes["ix_facts_concept_id_period_end"]
    # Checked here because test_models_and_migrations_agree can't: Alembic
    # compares an index's name, columns and uniqueness, not its access method,
    # options or WHERE.
    assert indexes[BM25_INDEX].endswith(
        "USING bm25 (text) WITH (text_config=english) WHERE searchable"
    )


def test_models_and_migrations_agree(migrated: Settings) -> None:
    """A model change without a migration (or the reverse) fails here."""
    assert run_sync(migrated, schema_diff) == []


def test_downgrade_base_removes_everything(settings: Settings) -> None:
    config = alembic_config(settings)
    command.upgrade(config, "head")
    command.downgrade(config, "base")

    assert run_sync(settings, tables) == {"alembic_version"}
    assert not {"vector", "pg_trgm", "pg_textsearch"} & run_sync(settings, extensions)
    assert run_sync(settings, queue_functions_and_types) == set()


async def round_trip(settings: Settings) -> None:
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    embedding = [i / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]

    async with sessions.begin() as session:
        company = Company(name="Muster AG")
        session.add(company)
        await session.flush()
        session.add(CompanyAlias(company_id=company.id, alias="Muster"))
        document = Document(
            sha256="0" * 64,
            file_path="muster/2023.pdf",
            file_size=181515,
            file_mtime=datetime(2026, 11, 6, 17, 48, 1, 123456, tzinfo=UTC),
            status="registered",
            company_id=company.id,
            title="Bilanz per 31. Dezember 2023",
            report_year=2023,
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
                    company_id=company.id,
                    position=0,
                    kind="text",
                    page=6,
                    page_to=6,
                    searchable=True,
                    context="Muster AG, balance sheet, 2023",
                    text="Inventories are valued at cost.",
                    embedding=embedding,
                ),
            ]
        )

    async with sessions.begin() as session:
        assert await session.scalar(select(Document.report_year)) == 2023
        stored = await session.scalar(select(Chunk.embedding))
        assert stored is not None
        assert [float(x) for x in stored] == pytest.approx(embedding)
        assert await session.scalar(select(Fact.value)) == Decimal("1234500.50")

        await session.execute(delete(Document).where(Document.id == document.id))

    async with sessions.begin() as session:
        for model in (DocTable, Fact, Chunk):
            count = await session.scalar(select(func.count()).select_from(model))
            assert count == 0, model.__tablename__

        await session.execute(delete(Company).where(Company.id == company.id))

    async with sessions.begin() as session:
        assert await session.scalar(select(func.count(CompanyAlias.alias))) == 0

    await engine.dispose()


def test_round_trip_with_vector_and_cascade(migrated: Settings) -> None:
    asyncio.run(round_trip(migrated))


async def request_log_round_trip(settings: Settings) -> None:
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    row = RequestLog(
        question="What were Muster's sales in 2023?",
        companies=[{"id": 1, "name": "Muster AG"}],
        chunks=[
            {
                "chunk_id": 7,
                "document_id": 3,
                "page": 4,
                "page_to": 5,
                "score": 0.0325,
                "cited": True,
            }
        ],
        reranker=False,
        tool_calls=[{"name": "search", "args": {"query": "sales 2023"}}],
        answer="Sales were 1,234.",
        answer_kind="answer",
        problems=[],
        model="qwen3:4b-instruct-2507-q4_K_M",
        llm_calls=2,
        input_tokens=None,
        output_tokens=None,
        duration_ms=1520,
    )
    try:
        async with sessions.begin() as session:
            session.add(row)
        async with sessions.begin() as session:
            stored = await session.scalar(select(RequestLog))
            assert stored is not None
            assert stored.chunks[0]["score"] == 0.0325
            assert stored.input_tokens is None
            assert stored.created_at is not None
            assert stored.feedback is None
    finally:
        await engine.dispose()


def test_request_log_stores_how_an_answer_was_produced(migrated: Settings) -> None:
    asyncio.run(request_log_round_trip(migrated))


def chunk_at(document_id: int, position: int, searchable: bool = True) -> Chunk:
    return Chunk(
        document_id=document_id,
        position=position,
        kind="table",
        page=1,
        page_to=2,
        table_index=0,
        searchable=searchable,
        context="",
        text="| Total | 94 |",
        embedding=[0.0] * EMBEDDING_DIM,
    )


def document_at(i: int) -> Document:
    return Document(
        sha256=str(i) * 64,
        file_path=f"{i}.pdf",
        file_size=1,
        file_mtime=datetime(2026, 12, 3, tzinfo=UTC),
        status="registered",
    )


async def repeat_position(settings: Settings) -> None:
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    try:
        async with sessions.begin() as session:
            documents = [document_at(i) for i in range(2)]
            session.add_all(documents)
            await session.flush()
            # The same position in two documents is fine.
            session.add_all([chunk_at(document.id, 0) for document in documents])

        with pytest.raises(IntegrityError, match="ix_chunks_document_id_position"):
            async with sessions.begin() as session:
                session.add(chunk_at(documents[0].id, 0))
    finally:
        await engine.dispose()


def test_a_position_is_unique_within_its_document(migrated: Settings) -> None:
    asyncio.run(repeat_position(migrated))


async def chunks_without_vectors(settings: Settings) -> None:
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    try:
        async with sessions.begin() as session:
            document = document_at(0)
            session.add(document)
            await session.flush()
            # The whole table next to its rows in row mode: never ranked.
            table = chunk_at(document.id, 0, searchable=False)
            table.embedding = None
            session.add(table)

        with pytest.raises(IntegrityError, match="ck_chunks_searchable_has_embedding"):
            async with sessions.begin() as session:
                row = chunk_at(document.id, 1)
                row.embedding = None
                session.add(row)
    finally:
        await engine.dispose()


def test_only_chunks_that_arent_searchable_can_lack_a_vector(
    migrated: Settings,
) -> None:
    asyncio.run(chunks_without_vectors(migrated))


def test_aliases_move_between_array_and_table(settings: Settings) -> None:
    """The migration that adds company_aliases keeps aliases in both directions."""
    config = alembic_config(settings)
    before, after = "8b24d15e1f92", "66e21fb81394"
    command.upgrade(config, before)

    def insert(connection: Connection) -> None:
        connection.execute(
            text(
                "INSERT INTO companies (name, aliases)"
                " VALUES ('Muster AG', '{Muster,Muster,MAG}'), ('Leer AG', '{}')"
            )
        )
        connection.commit()

    def aliases(connection: Connection) -> list[Any]:
        rows = connection.execute(
            text(
                "SELECT name, alias FROM company_aliases"
                " JOIN companies ON companies.id = company_id ORDER BY alias"
            )
        )
        return [tuple(row) for row in rows]

    def arrays(connection: Connection) -> dict[str, list[str]]:
        rows = connection.execute(text("SELECT name, aliases FROM companies"))
        return {name: names for name, names in rows}

    try:
        run_sync(settings, insert)
        command.upgrade(config, after)
        assert run_sync(settings, aliases) == [
            ("Muster AG", "MAG"),
            ("Muster AG", "Muster"),
        ]
        command.downgrade(config, before)
        assert run_sync(settings, arrays) == {
            "Muster AG": ["MAG", "Muster"],
            "Leer AG": [],
        }
    finally:
        command.downgrade(config, "base")
