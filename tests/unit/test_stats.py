"""Intervals that draw whole companies, and percentiles, on data with known results."""

import random

import pytest

from financial_rag.evaluation.stats import (
    Interval,
    cohen_kappa,
    interval,
    kappa_interval,
    percentile,
)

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


def table(yes_yes: int, yes_no: int, no_yes: int, no_no: int) -> list[tuple[str, str]]:
    """Pairs of two raters' labels from a 2 x 2 table."""
    return (
        [("yes", "yes")] * yes_yes
        + [("yes", "no")] * yes_no
        + [("no", "yes")] * no_yes
        + [("no", "no")] * no_no
    )


def test_kappa_of_the_textbook_table() -> None:
    # Observed agreement 0.7; by chance 0.5 x 0.6 + 0.5 x 0.4 = 0.5.
    assert cohen_kappa(table(20, 5, 10, 15)) == pytest.approx(0.4)


def test_kappa_is_one_for_full_agreement() -> None:
    assert cohen_kappa(table(10, 0, 0, 10)) == 1.0


def test_kappa_is_zero_for_agreement_by_chance_only() -> None:
    # Each rater says yes half the time, independently of the other.
    assert cohen_kappa(table(5, 5, 5, 5)) == 0.0


def test_kappa_is_below_zero_for_less_than_chance() -> None:
    assert cohen_kappa(table(0, 10, 10, 0)) == -1.0


def test_kappa_is_undefined_with_one_label_only() -> None:
    assert cohen_kappa(table(10, 0, 0, 0)) is None
    assert cohen_kappa([]) is None


def test_the_kappa_interval_draws_whole_companies_and_is_fixed() -> None:
    pairs = table(20, 5, 10, 15)
    companies = [f"c{n % 8}" for n in range(len(pairs))]

    found, skipped = kappa_interval(pairs, companies)
    again, _ = kappa_interval(pairs, companies)

    assert found == again
    assert found is not None
    assert found.mean == pytest.approx(0.4)
    assert found.low < 0.4 < found.high
    assert skipped == 0


def test_a_resample_with_one_label_is_skipped() -> None:
    # Company a holds all of one rater's "no": a resample without a has
    # only "yes" from that rater, so its kappa is undefined.
    pairs = [("yes", "yes"), ("yes", "yes"), ("no", "no"), ("yes", "yes")]

    found, skipped = kappa_interval(pairs, ["b", "b", "a", "c"], resamples=1_000)

    assert found is not None
    assert found.mean == 1.0
    # A resample misses a with probability (2/3)^3, about 30%.
    assert 200 < skipped < 400


def test_no_kappa_interval_without_kappa() -> None:
    assert kappa_interval(table(4, 0, 0, 0), ["a", "b", "c", "d"]) == (None, 0)
