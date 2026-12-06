"""Intervals that draw whole companies, and percentiles, on data with known results."""

import random

import pytest

from financial_rag.evaluation.stats import Interval, interval, percentile

COMPANIES = ["a"] * 10 + ["b"] * 10


def test_no_change_has_no_interval() -> None:
    assert interval([0.0] * 20, COMPANIES) == Interval(mean=0.0, low=0.0, high=0.0)


def test_the_same_change_everywhere_has_no_interval() -> None:
    assert interval([1.0] * 20, COMPANIES) == Interval(mean=1.0, low=1.0, high=1.0)


def test_whole_companies_are_drawn() -> None:
    # All of the change is in company a. A resample of a and a has mean 1, one of
    # b and b mean 0: each a quarter of them. Drawing single questions would
    # give a narrow interval around 0.5 instead.
    result = interval([1.0] * 10 + [0.0] * 10, COMPANIES)
    assert result == Interval(mean=0.5, low=0.0, high=1.0)


def test_the_interval_is_95_percent() -> None:
    # Three companies, the change only in a. A resample draws a three times with
    # probability 1/27 = 3.7%, so mean 1 lies in the top 5% but not the top 2.5%:
    # the 95% interval reaches 1, a 90% one would stop at 2/3.
    result = interval([1.0, 0.0, 0.0], ["a", "b", "c"])
    assert result == Interval(mean=pytest.approx(1 / 3), low=0.0, high=1.0)


def test_the_mean_is_over_questions_not_companies() -> None:
    assert interval([1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"]).mean == 0.75


def test_the_seed_fixes_the_interval() -> None:
    draw = random.Random(1)
    values = [draw.random() for _ in range(60)]
    companies = [f"c{i % 12}" for i in range(60)]
    first = interval(values, companies)
    assert interval(values, companies) == first
    assert interval(values, companies, seed=1) != first
    assert first.low < first.mean < first.high


def test_values_and_companies_must_pair_up() -> None:
    with pytest.raises(ValueError):
        interval([1.0, 0.0], ["a"])


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 50, 3.0),
        ([float(n) for n in range(1, 101)], 95, 95.05),
        ([2.0, 1.0], 50, 1.5),  # between the two values, in any order
        ([7.0], 95, 7.0),
    ],
)
def test_percentile(values: list[float], p: int, expected: float) -> None:
    assert percentile(values, p) == pytest.approx(expected)
