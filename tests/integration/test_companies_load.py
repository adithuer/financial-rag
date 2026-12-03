"""Loading the companies CSV into a real Postgres."""

from pathlib import Path
from typing import Any

import pytest
from helpers import FIXTURES, in_transaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Company, CompanyAlias, Document
from financial_rag.ingestion.importer import import_archive
from financial_rag.ingestion.metadata import (
    CompaniesResult,
    CompanyAliases,
    load_companies,
    read_metadata,
)

pytestmark = pytest.mark.integration


def listed(aliases: dict[str, tuple[str, ...]]) -> dict[str, CompanyAliases]:
    """What read_companies returns for a file with these rows."""
    return {
        name: CompanyAliases(company=name, aliases=names)
        for name, names in aliases.items()
    }


def load(settings: Settings, aliases: dict[str, tuple[str, ...]]) -> CompaniesResult:
    entries = listed(aliases)
    return in_transaction(settings, lambda session: load_companies(session, entries))


def stored(settings: Settings) -> dict[str, set[str]]:
    """Every company with its aliases."""

    async def read(session: AsyncSession) -> Any:
        rows = await session.execute(
            select(Company.name, CompanyAlias.alias).outerjoin(
                CompanyAlias, CompanyAlias.company_id == Company.id
            )
        )
        result: dict[str, set[str]] = {}
        for name, alias in rows:
            result.setdefault(name, set())
            if alias is not None:
                result[name].add(alias)
        return result

    return in_transaction(settings, read)


def company_ids(settings: Settings) -> dict[str, int]:
    async def read(session: AsyncSession) -> Any:
        return dict((await session.execute(select(Company.name, Company.id))).all())

    return in_transaction(settings, read)


def test_missing_companies_are_created_with_their_aliases(migrated: Settings) -> None:
    result = load(
        migrated,
        {"Muster AG": ("Muster", "MAG"), "Zimmer Biomet": ("Zimmer Holdings",)},
    )

    assert result == CompaniesResult(
        companies=2, created=2, aliases_added=3, aliases_removed=0
    )
    assert stored(migrated) == {
        "Muster AG": {"Muster", "MAG"},
        "Zimmer Biomet": {"Zimmer Holdings"},
    }


def test_imported_company_keeps_its_id_and_documents(
    migrated: Settings, archive: Path
) -> None:
    metadata = read_metadata(FIXTURES.parent / "metadata.csv")
    in_transaction(migrated, lambda session: import_archive(session, archive, metadata))
    before = company_ids(migrated)

    result = load(migrated, {"Muster AG": ("Muster",)})

    assert result.created == 0
    assert company_ids(migrated) == before

    async def muster_documents(session: AsyncSession) -> Any:
        return set(
            await session.scalars(
                select(Document.file_path).where(
                    Document.company_id == before["Muster AG"]
                )
            )
        )

    assert in_transaction(migrated, muster_documents) == {
        "de_basic.pdf",
        "de_prior_year.pdf",
    }


def test_loading_twice_changes_nothing(migrated: Settings) -> None:
    aliases = {"Muster AG": ("Muster", "MAG"), "Zimmer Biomet": ("Zimmer Holdings",)}
    load(migrated, aliases)
    before = company_ids(migrated), stored(migrated)

    result = load(migrated, aliases)

    assert result == CompaniesResult(
        companies=2, created=0, aliases_added=0, aliases_removed=0
    )
    assert (company_ids(migrated), stored(migrated)) == before


def test_changed_file_replaces_the_aliases(migrated: Settings) -> None:
    load(migrated, {"Muster AG": ("Muster", "MAG"), "Zimmer Biomet": ("Zimmer",)})

    result = load(
        migrated,
        {"Muster AG": ("Muster", "Muster Aktiengesellschaft"), "Zimmer Biomet": ()},
    )

    assert result == CompaniesResult(
        companies=2, created=0, aliases_added=1, aliases_removed=2
    )
    # An empty aliases cell removes them all; the company stays.
    assert stored(migrated) == {
        "Muster AG": {"Muster", "Muster Aktiengesellschaft"},
        "Zimmer Biomet": set(),
    }


def test_unlisted_company_keeps_its_aliases(migrated: Settings) -> None:
    load(migrated, {"Muster AG": ("Muster",), "Zimmer Biomet": ("Zimmer Holdings",)})

    load(migrated, {"Muster AG": ("MAG",)})

    assert stored(migrated) == {
        "Muster AG": {"MAG"},
        "Zimmer Biomet": {"Zimmer Holdings"},
    }


def test_two_companies_may_share_an_alias(migrated: Settings) -> None:
    load(
        migrated,
        {
            "The Hartford Financial Services Group": ("Hartford",),
            "Hartford Steam Boiler": ("Hartford",),
        },
    )

    assert stored(migrated) == {
        "The Hartford Financial Services Group": {"Hartford"},
        "Hartford Steam Boiler": {"Hartford"},
    }
