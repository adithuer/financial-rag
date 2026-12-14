"""query_metrics against a real Postgres."""

import asyncio
from decimal import Decimal
from typing import Any

import pytest
from helpers import FakeTei, add_company, in_transaction, new_document
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.models import Company, CompanyMetric, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.documents import PROCESSED, SUPERSEDED
from financial_rag.query.tools.metrics import (
    MetricsAnswer,
    MetricsArguments,
    query_metrics,
    query_metrics_tool,
    render,
)
from financial_rag.query.tools.reading import Reading

pytestmark = pytest.mark.integration

# Company -> (metric, value in millions, currency, method, page) of 2022.
METRICS: dict[str, list[tuple[str, int, str, str, int | None]]] = {
    "Acme Corp": [
        ("equity_total", -6_003, "USD", "reported", 47),
        ("equity_parent", -6_010, "USD", "reported", 47),
        ("net_income", 5, "USD", "reported", 30),
        ("total_assets", 100, "USD", "reported", 47),
    ],
    "Globex": [
        ("equity_total", 8_735, "USD", "parent", None),
        ("equity_parent", 8_735, "USD", "reported", 52),
    ],
    # Doesn't add up: 8,735 + 0 isn't -3,448.
    "Unum Group": [
        ("equity_total", -3_448, "USD", "reported", 80),
        ("equity_parent", 8_735, "USD", "reported", 80),
        ("equity_noncontrolling", 0, "USD", "reported", 80),
    ],
    "Hooli": [
        ("equity_total", 100, "USD", "calculated", None),
        ("equity_parent", -50, "USD", "reported", 9),
        ("equity_noncontrolling", 150, "USD", "reported", 9),
    ],
    "Rigiblick AG": [("equity_total", -10, "CHF", "reported", 3)],
    # No values, but current documents: listed as no data.
    "Initech": [],
}
# Only superseded documents: never listed.
FORMER = "Former Corp"


@pytest.fixture
def stored(migrated: Settings) -> Settings:
    async def add(session: AsyncSession) -> None:
        for name, values in METRICS.items():
            company = await add_company(session, name)
            document = await new_document(session, company, PROCESSED)
            await session.execute(
                update(Document)
                .where(Document.id == document)
                .values(title=f"{name} 10-K 2022")
            )
            for metric, millions, unit, method, page in values:
                session.add(
                    CompanyMetric(
                        metric=metric,
                        fiscal_year=2022,
                        company_id=company,
                        value=Decimal(millions) * 1_000_000,
                        unit=unit,
                        method=method,
                        document_id=document,
                        page=page,
                    )
                )
        former = await add_company(session, FORMER)
        await new_document(session, former, SUPERSEDED)

    in_transaction(migrated, add)
    return migrated


def ask(stored: Settings, **arguments: Any) -> MetricsAnswer:
    defaults: dict[str, Any] = {
        "metric": "equity_total",
        "fiscal_year": 2022,
        "comparison": "<",
        "limit_millions": 0,
    }
    query = MetricsArguments.model_validate(defaults | arguments)
    return in_transaction(stored, lambda session: query_metrics(session, query))


def groups(answer: MetricsAnswer) -> dict[str, str]:
    return {company.name: company.group for company in answer.companies}


def test_negative_equity_lists_every_company_exactly_once(stored: Settings) -> None:
    answer = ask(stored)

    names = [company.name for company in answer.companies]
    assert sorted(names) == sorted(METRICS)
    assert len(names) == len(set(names))
    assert groups(answer) == {
        "Acme Corp": "match",
        # A sign compares across currencies.
        "Rigiblick AG": "match",
        "Globex": "no_match",
        "Hooli": "no_match",
        "Unum Group": "unclear",
        "Initech": "no_data",
    }
    assert [company.group for company in answer.companies] == [
        "match",
        "match",
        "no_match",
        "no_match",
        "unclear",
        "no_data",
    ]


def test_a_missing_value_is_never_zero(stored: Settings) -> None:
    answer = ask(stored, metric="net_income", limit_millions=1)

    assert groups(answer) == {
        "Acme Corp": "no_match",
        "Globex": "no_data",
        "Unum Group": "no_data",
        "Hooli": "no_data",
        "Rigiblick AG": "no_data",
        "Initech": "no_data",
    }


@pytest.mark.parametrize(
    ("comparison", "group"),
    [("<", "no_match"), ("<=", "match"), (">", "no_match"), (">=", "match")],
)
def test_each_comparison(stored: Settings, comparison: str, group: str) -> None:
    answer = ask(
        stored, metric="total_assets", comparison=comparison, limit_millions=100
    )

    assert groups(answer)["Acme Corp"] == group


def test_another_currency_isnt_compared_with_a_limit(stored: Settings) -> None:
    answer = ask(stored, limit_millions=1_000)

    assert groups(answer)["Rigiblick AG"] == "other_currency"
    assert groups(answer)["Acme Corp"] == "match"


def test_the_answer_names_the_metric_and_shows_how_each_value_was_found(
    stored: Settings,
) -> None:
    text = render(ask(stored))

    lines = text.splitlines()
    assert lines[0] == (
        "Total equity (equity_total), fiscal year 2022, below 0 million USD: "
        "2 of 6 companies match."
    )
    assert (
        "- Acme Corp: -6,003 million USD (reported; Acme Corp 10-K 2022, page 47)"
        in lines
    )
    assert (
        "- Globex: 8,735 million USD (equal to shareholders' equity; Globex 10-K 2022)"
        in lines
    )
    assert "- Initech" in lines
    assert "Unclear: total equity isn't shareholders' equity plus" in text
    assert (
        "- Unum Group: Total equity -3,448 million USD (reported; Unum Group 10-K "
        "2022, page 80); Shareholders' equity 8,735 million USD" in text
    )
    assert FORMER not in text


def test_different_signs_show_both_metrics(stored: Settings) -> None:
    text = render(ask(stored))

    assert (
        "- Hooli: 100 million USD (shareholders' equity plus non-controlling "
        "interests; Hooli 10-K 2022). Different signs: Shareholders' equity "
        "-50 million USD (reported; Hooli 10-K 2022, page 9); Total equity 100 "
        "million USD" in text
    )


def test_shareholders_equity_also_checks_that_the_values_add_up(
    stored: Settings,
) -> None:
    answer = ask(stored, metric="equity_parent", comparison=">", limit_millions=0)

    assert groups(answer)["Unum Group"] == "unclear"
    assert groups(answer)["Globex"] == "match"


@pytest.mark.parametrize(
    "arguments",
    [
        {"metric": "equity_noncontrolling"},
        {"metric": "revenue"},
        {"fiscal_year": 1800},
        {"comparison": "=="},
        {"currency": "usd"},
        {"company": "Acme Corp"},
    ],
    ids=["noncontrolling", "unknown metric", "year", "comparison", "currency", "extra"],
)
def test_wrong_arguments_are_rejected(arguments: dict[str, Any]) -> None:
    valid = {
        "metric": "equity_total",
        "fiscal_year": 2022,
        "comparison": "<",
        "limit_millions": 0,
    }
    with pytest.raises(ValidationError):
        MetricsArguments.model_validate(valid | arguments)


def test_the_tool_returns_the_rendered_answer(stored: Settings) -> None:
    async def main() -> Any:
        engine = create_engine(stored)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                reading = Reading(session, tei, tei, stored.retrieval, (), "")
                tool = query_metrics_tool(reading)
                return await tool.ainvoke(
                    {
                        "metric": "equity_total",
                        "fiscal_year": 2022,
                        "comparison": "<",
                        "limit_millions": 0,
                    }
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    assert asyncio.run(main()) == render(ask(stored))


def test_a_company_list_keeps_only_its_companies(stored: Settings) -> None:
    async def main() -> Any:
        engine = create_engine(stored)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                ids = await session.scalars(
                    select(Company.id).where(Company.name.in_(["Acme Corp", "Initech"]))
                )
                reading = Reading(session, tei, tei, stored.retrieval, tuple(ids), "")
                await query_metrics_tool(reading).ainvoke(
                    {
                        "metric": "equity_total",
                        "fiscal_year": 2022,
                        "comparison": "<",
                        "limit_millions": 0,
                    }
                )
                return reading.all_companies
        finally:
            await tei.aclose()
            await engine.dispose()

    assert groups(asyncio.run(main())) == {"Acme Corp": "match", "Initech": "no_data"}
