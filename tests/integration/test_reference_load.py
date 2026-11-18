"""Loading concepts.yaml into a real Postgres."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Concept, ConceptMap
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.reference import (
    ConceptEntry,
    LoadResult,
    load_reference,
    read_concepts,
)

pytestmark = pytest.mark.integration

REPO_CONCEPTS = Path(__file__).resolve().parents[2] / "reference_data" / "concepts.yaml"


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


def load(settings: Settings, entries: list[ConceptEntry]) -> LoadResult:
    return in_transaction(settings, lambda session: load_reference(session, entries))


def concept_map(settings: Settings) -> dict[tuple[str, str], tuple[str, str, datetime]]:
    """(raw_label, language) -> (concept code, set_by, set_at)."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(
                ConceptMap.raw_label,
                ConceptMap.language,
                Concept.code,
                ConceptMap.set_by,
                ConceptMap.set_at,
            ).join(Concept)
        )
        return {(r[0], r[1]): (r[2], r[3], r[4]) for r in rows}

    return in_transaction(settings, read)


def concepts(settings: Settings) -> dict[str, tuple[str, str | None]]:
    """code -> (label, parent code)."""

    async def read(session: AsyncSession) -> Any:
        rows = (await session.execute(select(Concept))).scalars().all()
        codes = {row.id: row.code for row in rows}
        return {
            row.code: (row.label, codes.get(row.parent_id) if row.parent_id else None)
            for row in rows
        }

    return in_transaction(settings, read)


def concept(code: str, de: list[str], parent: str | None = None) -> ConceptEntry:
    return ConceptEntry.model_validate(
        {
            "code": code,
            "statement": "balance_sheet",
            "parent": parent,
            "balance_side": "debit",
            "labels": {"de": de, "fr": [f"{code} fr"], "en": [f"{code} en"]},
        }
    )


def test_repo_file_loads_twice_without_changes(migrated: Settings) -> None:
    entries = read_concepts(REPO_CONCEPTS)
    label_count = sum(
        len(labels)
        for entry in entries
        for labels in entry.labels.model_dump().values()
    )

    first = load(migrated, entries)
    concepts_before, map_before = concepts(migrated), concept_map(migrated)
    second = load(migrated, entries)

    assert first == second == LoadResult(len(entries), label_count, 0)
    # Same rows, and set_at untouched: the second run changed nothing.
    assert concepts(migrated) == concepts_before
    assert concept_map(migrated) == map_before
    assert concepts_before["inventories"] == (
        "Inventories and non-invoiced services",
        "current_assets",
    )
    assert concepts_before["total_assets"][1] is None
    assert map_before[("Vorräte", "de")][:2] == ("inventories", "seed")


def test_parents_resolve_whatever_the_order(migrated: Settings) -> None:
    load(
        migrated,
        [concept("child", ["Kind"], parent="root"), concept("root", ["Wurzel"])],
    )

    assert concepts(migrated)["child"] == ("child en", "root")


def test_reviewed_mapping_is_never_changed(migrated: Settings) -> None:
    entries = [concept("a", ["Vorräte"]), concept("b", ["Warenlager"])]
    load(migrated, entries)

    async def review(session: AsyncSession) -> None:
        b = await session.scalar(select(Concept.id).where(Concept.code == "b"))
        await session.execute(
            update(ConceptMap)
            .where(ConceptMap.raw_label == "Vorräte")
            .values(concept_id=b, set_by="alice")
        )

    in_transaction(migrated, review)
    reviewed = concept_map(migrated)[("Vorräte", "de")]

    result = load(migrated, entries)

    assert concept_map(migrated)[("Vorräte", "de")] == reviewed
    assert reviewed[:2] == ("b", "alice")
    assert result.skipped_labels == 1
    assert result.seed_labels == 5  # 6 labels in the file, one owned by review


def test_removed_and_moved_labels_follow_the_file(migrated: Settings) -> None:
    load(migrated, [concept("a", ["X", "Y", "W"]), concept("b", ["Z"])])
    before = concept_map(migrated)

    load(migrated, [concept("a", ["X"]), concept("b", ["Z", "Y"])])
    after = concept_map(migrated)

    assert ("W", "de") not in after
    assert after[("Y", "de")][0] == "b"
    assert after[("Y", "de")][2] > before[("Y", "de")][2]
    assert after[("X", "de")] == before[("X", "de")]


def test_concept_missing_from_file_stops_the_load(migrated: Settings) -> None:
    load(migrated, [concept("a", ["X"]), concept("b", ["Y"])])
    before = concepts(migrated), concept_map(migrated)

    with pytest.raises(ValueError, match="not in the file: b"):
        load(migrated, [concept("a", ["X", "New"])])

    assert (concepts(migrated), concept_map(migrated)) == before
