from decimal import Decimal

import pytest

from financial_rag.db.models import CompanyMetric
from financial_rag.ingestion.metrics import equity_total_row
from financial_rag.query.extract import Extracted

REPORT = 7
NOT_FOUND = Extracted("not_found", REPORT)
UNCLEAR = Extracted("unclear", REPORT, printed="8,735", problem="no scale")


def found(value: int, page: int, currency: str = "USD") -> Extracted:
    return Extracted(
        "found", REPORT, value=Decimal(value), currency=currency, page=page
    )


def row(
    total: Extracted, parent: Extracted, noncontrolling: Extracted
) -> tuple[Decimal, str, str, int | None] | None:
    metric = equity_total_row(
        total, parent, noncontrolling, company_id=3, fiscal_year=2022
    )
    if metric is None:
        return None
    assert isinstance(metric, CompanyMetric)
    assert (
        metric.metric,
        metric.company_id,
        metric.fiscal_year,
        metric.document_id,
    ) == (
        "equity_total",
        3,
        2022,
        REPORT,
    )
    return metric.value, metric.unit, metric.method, metric.page


def test_a_reported_total_is_stored_with_its_page() -> None:
    assert row(found(-6_003, 47), found(-6_010, 47), found(7, 47)) == (
        Decimal(-6_003),
        "USD",
        "reported",
        47,
    )


def test_without_a_total_it_is_shareholders_equity_plus_noncontrolling() -> None:
    assert row(NOT_FOUND, found(8_735, 52), found(120, 52)) == (
        Decimal(8_855),
        "USD",
        "calculated",
        None,
    )


def test_without_both_it_is_shareholders_equity() -> None:
    assert row(NOT_FOUND, found(8_735, 52), NOT_FOUND) == (
        Decimal(8_735),
        "USD",
        "parent",
        None,
    )


@pytest.mark.parametrize(
    ("total", "parent", "noncontrolling"),
    [
        # An unclear total isn't replaced by another value.
        (UNCLEAR, found(8_735, 52), found(120, 52)),
        # An unclear non-controlling interest isn't "none".
        (NOT_FOUND, found(8_735, 52), UNCLEAR),
        (NOT_FOUND, NOT_FOUND, found(120, 52)),
        (NOT_FOUND, UNCLEAR, NOT_FOUND),
        (NOT_FOUND, found(8_735, 52), found(120, 52, "EUR")),
    ],
    ids=[
        "total unclear",
        "noncontrolling unclear",
        "no shareholders' equity",
        "shareholders' equity unclear",
        "two currencies",
    ],
)
def test_no_total_where_the_rules_give_none(
    total: Extracted, parent: Extracted, noncontrolling: Extracted
) -> None:
    assert row(total, parent, noncontrolling) is None
