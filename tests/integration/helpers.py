"""Helpers for the integration tests; fixtures are in conftest.py."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.parsing.model import ParsedDocument

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdfs"


class FakeParser:
    """Stands in for Parser, so a test needs no models; keeps the bytes it was given."""

    def __init__(self) -> None:
        self.parsed: list[bytes] = []

    def parse(self, pdf: bytes) -> ParsedDocument:
        self.parsed.append(pdf)
        return ParsedDocument(pages=[], items=[])


def in_transaction[T](
    settings: Settings, work: Callable[[AsyncSession], Awaitable[T]]
) -> T:
    """Run work in one committed transaction (rolled back if it raises)."""

    async def main() -> T:
        engine = create_engine(settings)
        try:
            async with create_sessionmaker(engine).begin() as session:
                return await work(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def statuses(settings: Settings) -> dict[int, str]:
    """Document id -> status."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(select(Document.id, Document.status))
        return dict(rows.all())

    return in_transaction(settings, read)


def jobs(settings: Settings) -> list[tuple[str, int]]:
    """(task name, document id) of every job in the queue, sorted; repeats stay."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            text(
                "SELECT task_name, (args->>'document_id')::bigint"
                " FROM procrastinate_jobs ORDER BY 2, 1"
            )
        )
        return [tuple(row) for row in rows]

    return in_transaction(settings, read)
