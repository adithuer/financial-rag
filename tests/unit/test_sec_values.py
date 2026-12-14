from datetime import date
from decimal import Decimal
from typing import Any

from financial_rag.evaluation.sec import SecValue, expected_values

TENK = "0000063908-23-000011"
AMENDED = "0000063908-23-000020"
EARLIER = "0000063908-22-000010"
QUARTER = "0000063908-22-000030"
TOTAL = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def fact(
    val: int,
    end: str,
    accn: str = TENK,
    form: str = "10-K",
    fy: int = 2022,
    fp: str = "FY",
    filed: str = "2023-02-23",
    start: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "end": end,
        "val": val,
        "accn": accn,
        "fy": fy,
        "fp": fp,
        "form": form,
        "filed": filed,
    }
    if start:
        entry["start"] = start
    return entry


def facts(**tags: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "facts": {
            "us-gaap": {
                tag: {"units": {"USD": entries}} for tag, entries in tags.items()
            }
        }
    }


def test_each_metric_is_the_10ks_value_at_the_fiscal_years_end() -> None:
    companyfacts = facts(
        Assets=[
            # The previous year's column of the same 10-K.
            fact(53_854, "2021-12-31"),
            fact(50_436, "2022-12-31"),
        ],
        StockholdersEquity=[fact(-4_601, "2021-12-31"), fact(-6_003, "2022-12-31")],
        NetIncomeLoss=[
            fact(7_545, "2021-12-31", start="2021-01-01"),
            fact(6_177, "2022-12-31", start="2022-01-01"),
            # The fourth quarter, also in the 10-K.
            fact(1_900, "2022-12-31", start="2022-10-01"),
        ],
    )

    result = expected_values(companyfacts, 2022)

    assert (result.accession, result.period_end, result.unclear) == (
        TENK,
        date(2022, 12, 31),
        False,
    )
    assert result.values == {
        "total_assets": SecValue(Decimal(50_436), "reported"),
        "equity_parent": SecValue(Decimal(-6_003), "reported"),
        "net_income": SecValue(Decimal(6_177), "reported"),
        # Neither a total nor non-controlling interests reported.
        "equity_total": SecValue(Decimal(-6_003), "parent"),
    }
    assert result.problems == []


def test_a_reported_total_is_taken() -> None:
    companyfacts = facts(
        StockholdersEquity=[fact(100, "2022-12-31")],
        MinorityInterest=[fact(20, "2022-12-31")],
        **{TOTAL: [fact(120, "2022-12-31")]},
    )

    result = expected_values(companyfacts, 2022)

    assert result.values["equity_total"] == SecValue(Decimal(120), "reported")
    assert result.values["equity_noncontrolling"] == SecValue(Decimal(20), "reported")
    assert not result.unclear


def test_without_a_total_it_is_shareholders_equity_plus_noncontrolling() -> None:
    companyfacts = facts(
        StockholdersEquity=[fact(100, "2022-12-31")],
        MinorityInterest=[fact(20, "2022-12-31")],
    )

    result = expected_values(companyfacts, 2022)

    assert result.values["equity_total"] == SecValue(Decimal(120), "calculated")


def test_values_that_dont_add_up_are_unclear() -> None:
    # As Unum Group reported for the end of 2022, in millions.
    companyfacts = facts(
        StockholdersEquity=[fact(8_735_000_000, "2022-12-31")],
        MinorityInterest=[fact(0, "2022-12-31")],
        **{TOTAL: [fact(-3_448_000_000, "2022-12-31")]},
    )

    assert expected_values(companyfacts, 2022).unclear


def test_a_difference_of_up_to_one_million_adds_up() -> None:
    companyfacts = facts(
        StockholdersEquity=[fact(8_735_000_000, "2022-12-31")],
        MinorityInterest=[fact(20_000_000, "2022-12-31")],
        **{TOTAL: [fact(8_756_000_000, "2022-12-31")]},
    )

    assert not expected_values(companyfacts, 2022).unclear


def test_amendments_quarters_and_other_years_dont_count() -> None:
    companyfacts = facts(
        Assets=[
            fact(1, "2022-12-31", accn=AMENDED, form="10-K/A", filed="2023-05-01"),
            fact(2, "2022-09-30", accn=QUARTER, form="10-Q", fp="Q3"),
            fact(3, "2021-12-31", accn=EARLIER, fy=2021, filed="2022-02-20"),
            fact(50_436, "2022-12-31"),
        ],
    )

    result = expected_values(companyfacts, 2022)

    assert result.accession == TENK
    assert result.values == {"total_assets": SecValue(Decimal(50_436), "reported")}


def test_a_missing_tag_is_missing_never_zero() -> None:
    result = expected_values(facts(Assets=[fact(50_436, "2022-12-31")]), 2022)

    assert set(result.values) == {"total_assets"}


def test_without_a_10k_for_the_year_nothing_is_expected() -> None:
    companyfacts = facts(Assets=[fact(3, "2021-12-31", accn=EARLIER, fy=2021)])

    result = expected_values(companyfacts, 2022)

    assert (result.accession, result.values, result.problems) == (
        None,
        {},
        ["no 10-K for the year"],
    )


def test_a_metric_ending_on_another_date_is_a_problem() -> None:
    companyfacts = facts(
        Assets=[fact(50_436, "2022-12-31")],
        # Only the previous year's value is tagged in this 10-K.
        StockholdersEquity=[fact(-4_601, "2021-12-31")],
    )

    result = expected_values(companyfacts, 2022)

    assert set(result.values) == {"total_assets"}
    assert result.problems == ["equity_parent ends on 2021-12-31, not on 2022-12-31"]


def test_a_fiscal_year_ending_in_another_month() -> None:
    # Nike's fiscal 2022 ended on May 31, 2022: 52 weeks of net income.
    companyfacts = facts(
        Assets=[fact(40_321, "2022-05-31")],
        NetIncomeLoss=[fact(6_046, "2022-05-31", start="2021-06-01")],
    )

    result = expected_values(companyfacts, 2022)

    assert result.period_end == date(2022, 5, 31)
    assert result.values["net_income"] == SecValue(Decimal(6_046), "reported")
