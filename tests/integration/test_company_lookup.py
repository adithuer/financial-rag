"""The company lookup against a real Postgres with pg_trgm."""

import hashlib
from datetime import UTC, datetime

import pytest
from helpers import in_transaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Company, CompanyAlias, Document
from financial_rag.ingestion.documents import MISSING, PROCESSED, SUPERSEDED
from financial_rag.query.companies import (
    FUZZY_THRESHOLD,
    CompanyLookup,
    company_keys,
    lookup_companies,
)

pytestmark = pytest.mark.integration

# Company -> its aliases and the status of its one document.
COMPANIES: dict[str, tuple[tuple[str, ...], str]] = {
    "Visa Inc.": ((), PROCESSED),
    "American Express": ((), PROCESSED),
    "Zimmer Biomet": (("Zimmer Holdings",), PROCESSED),
    "STMicroelectronics N.V.": ((), PROCESSED),
    # Only documents that are no longer current.
    "Alter Name AG": ((), SUPERSEDED),
    "Verschwunden AG": (("Verschwunden Holding",), MISSING),
}


@pytest.fixture
def companies(migrated: Settings) -> Settings:
    async def add(session: AsyncSession) -> None:
        for name, (aliases, status) in COMPANIES.items():
            company = Company(name=name)
            session.add(company)
            await session.flush()
            session.add_all(
                CompanyAlias(company_id=company.id, alias=alias) for alias in aliases
            )
            session.add(
                Document(
                    sha256=hashlib.sha256(name.encode()).hexdigest(),
                    file_path=f"{name}.pdf",
                    file_size=1,
                    file_mtime=datetime(2026, 1, 1, tzinfo=UTC),
                    status=status,
                    company_id=company.id,
                )
            )

    in_transaction(migrated, add)
    return migrated


def lookup(settings: Settings, question: str) -> CompanyLookup:
    return in_transaction(settings, lambda session: lookup_companies(session, question))


def named(result: CompanyLookup) -> list[tuple[str, str]]:
    return [(match.name, match.key) for match in result.companies]


def test_found_by_name(companies: Settings) -> None:
    result = lookup(companies, "What was Visa Inc.'s payment volume in 2007?")

    assert result.kind == "found"
    assert named(result) == [("Visa Inc.", "visa inc")]
    assert result.companies[0].score == 1.0


def test_found_by_alias(companies: Settings) -> None:
    result = lookup(companies, "What were Zimmer Holdings, Inc.'s inventories?")

    assert result.kind == "found"
    assert named(result) == [("Zimmer Biomet", "zimmer holdings")]


def test_several_named_companies_are_found(companies: Settings) -> None:
    result = lookup(companies, "Visa's volume compared with American Express")

    assert result.kind == "found"
    assert named(result) == [
        ("Visa Inc.", "visa"),
        ("American Express", "american express"),
    ]


def test_typo_is_found_by_trigram(companies: Settings) -> None:
    result = lookup(companies, "What was the gross margin for STMicrroelectronics?")

    assert result.kind == "found"
    assert named(result) == [("STMicroelectronics N.V.", "stmicroelectronics")]
    assert FUZZY_THRESHOLD <= result.companies[0].score < 1.0


def test_near_misses_of_several_companies_are_candidates(
    companies: Settings,
) -> None:
    async def add(session: AsyncSession) -> None:
        company = Company(name="ST Holding")
        session.add(company)
        await session.flush()
        session.add(CompanyAlias(company_id=company.id, alias="STMicroelectronics"))
        session.add(
            Document(
                sha256="f" * 64,
                file_path="st.pdf",
                file_size=1,
                file_mtime=datetime(2026, 1, 1, tzinfo=UTC),
                status=PROCESSED,
                company_id=company.id,
            )
        )

    in_transaction(companies, add)

    result = lookup(companies, "What was the gross margin for STMicrroelectronics?")

    assert result.kind == "candidates"
    assert {match.name for match in result.companies} == {
        "STMicroelectronics N.V.",
        "ST Holding",
    }


def test_question_without_a_company_finds_none(companies: Settings) -> None:
    result = lookup(companies, "What is the average revenue for 2017 to 2019?")

    assert result == CompanyLookup("none")


def test_companies_without_current_documents_are_ignored(
    companies: Settings,
) -> None:
    question = "What did Alter Name AG and Verschwunden Holding report?"

    assert lookup(companies, question) == CompanyLookup("none")


def test_company_keys_are_those_of_names_and_aliases(companies: Settings) -> None:
    async def keys(session: AsyncSession) -> set[str]:
        ids = await session.scalars(
            select(Company.id).where(Company.name.in_(["Visa Inc.", "Zimmer Biomet"]))
        )
        return await company_keys(session, list(ids))

    assert in_transaction(companies, keys) == {
        "visa inc",
        "visa",
        "zimmer biomet",
        "zimmer holdings",
    }
