"""Reference data: the concept list in reference_data/concepts.yaml."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter
from sqlalchemy import delete, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Concept, ConceptMap

# set_by of the concept_map rows that come from concepts.yaml.
SEED = "seed"

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
LabelList = Annotated[list[Label], Field(min_length=1)]


class Labels(BaseModel):
    """Standard labels per language. All of them are seeded into concept_map."""

    model_config = ConfigDict(extra="forbid")

    de: LabelList
    fr: LabelList
    en: LabelList


class ConceptEntry(BaseModel):
    """One line item. The first English label becomes concepts.label."""

    model_config = ConfigDict(extra="forbid")

    code: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
    statement: Literal["balance_sheet"]
    # Empty for a root such as total_assets; each parent equals the sum of its children.
    parent: str | None = None
    balance_side: Literal["debit", "credit"]
    labels: Labels


def check_concepts(entries: list[ConceptEntry]) -> None:
    """Raise one ValueError listing every problem that would break the hierarchy."""
    problems: list[str] = []

    counts = Counter(entry.code for entry in entries)
    problems += [f"duplicate code: {code}" for code, n in counts.items() if n > 1]

    parents = {entry.code: entry.parent for entry in entries}
    problems += [
        f"{entry.code}: parent {entry.parent} does not exist"
        for entry in entries
        if entry.parent is not None and entry.parent not in parents
    ]

    cycles: set[tuple[str, ...]] = set()
    for code in parents:
        chain: list[str] = []
        current: str | None = code
        while current is not None and current in parents and current not in chain:
            chain.append(current)
            current = parents[current]
        if current is not None and current in chain:
            cycles.add(tuple(sorted(chain[chain.index(current) :])))
    problems += [f"cycle: {' -> '.join(cycle)}" for cycle in sorted(cycles)]

    # (label, language) is the primary key of concept_map.
    owners: dict[tuple[str, str], list[str]] = {}
    for entry in entries:
        for language, labels in entry.labels.model_dump().items():
            for label in labels:
                owners.setdefault((label, language), []).append(entry.code)
    problems += [
        f"label {label!r} ({language}) used more than once: {', '.join(codes)}"
        for (label, language), codes in owners.items()
        if len(codes) > 1
    ]

    if problems:
        raise ValueError("invalid concept list:\n" + "\n".join(problems))


def read_concepts(path: Path) -> list[ConceptEntry]:
    """Read, validate and check the concept file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = TypeAdapter(list[ConceptEntry]).validate_python(data)
    check_concepts(entries)
    return entries


@dataclass(frozen=True)
class LoadResult:
    concepts: int
    # Seed rows in concept_map after the load.
    seed_labels: int
    # Labels from the file that a reviewed mapping already owns.
    skipped_labels: int


async def load_reference(
    session: AsyncSession, entries: list[ConceptEntry]
) -> LoadResult:
    """Write the concept list and its seed labels; idempotent, never commits.

    Concepts are upserted by code. Seed rows in concept_map follow the file;
    rows set in review (set_by other than "seed") are never changed.
    """
    in_database = set(await session.scalars(select(Concept.code)))
    removed = sorted(in_database - {entry.code for entry in entries})
    if removed:
        # Facts may point to them, so removing a concept is a manual decision.
        raise ValueError(
            "concepts in the database but not in the file: " + ", ".join(removed)
        )

    concepts = insert(Concept).values(
        [
            {
                "code": entry.code,
                "label": entry.labels.en[0],
                "statement": entry.statement,
                "balance_side": entry.balance_side,
            }
            for entry in entries
        ]
    )
    await session.execute(
        concepts.on_conflict_do_update(
            index_elements=[Concept.code],
            set_={
                "label": concepts.excluded.label,
                "statement": concepts.excluded.statement,
                "balance_side": concepts.excluded.balance_side,
            },
        )
    )

    # Second pass: every concept has an id now, whatever the order in the file.
    ids = dict((await session.execute(select(Concept.code, Concept.id))).all())
    await session.execute(
        update(Concept),
        [
            {
                "id": ids[entry.code],
                "parent_id": ids[entry.parent] if entry.parent else None,
            }
            for entry in entries
        ],
    )

    wanted = {
        (label, language): ids[entry.code]
        for entry in entries
        for language, labels in entry.labels.model_dump().items()
        for label in labels
    }
    key = tuple_(ConceptMap.raw_label, ConceptMap.language)
    await session.execute(
        delete(ConceptMap).where(ConceptMap.set_by == SEED, key.not_in(list(wanted)))
    )
    labels = insert(ConceptMap).values(
        [
            {
                "raw_label": label,
                "language": language,
                "concept_id": concept_id,
                "set_by": SEED,
            }
            for (label, language), concept_id in wanted.items()
        ]
    )
    await session.execute(
        labels.on_conflict_do_update(
            index_elements=[ConceptMap.raw_label, ConceptMap.language],
            set_={"concept_id": labels.excluded.concept_id, "set_at": func.now()},
            # Reviewed rows win; unchanged seed rows keep their set_at.
            where=(ConceptMap.set_by == SEED)
            & ConceptMap.concept_id.is_distinct_from(labels.excluded.concept_id),
        )
    )

    count = select(func.count()).select_from(ConceptMap)
    seed = await session.scalar(count.where(ConceptMap.set_by == SEED))
    skipped = await session.scalar(
        count.where(ConceptMap.set_by != SEED, key.in_(list(wanted)))
    )
    return LoadResult(
        concepts=len(entries), seed_labels=seed or 0, skipped_labels=skipped or 0
    )
