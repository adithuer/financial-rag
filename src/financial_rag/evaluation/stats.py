"""Statistics for the evaluation reports: intervals that draw whole companies, and percentiles."""

import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    mean: float
    # The 95% interval.
    low: float
    high: float


def interval(
    values: Sequence[float],
    companies: Sequence[str],
    resamples: int = 10_000,
    seed: int = 0,
) -> Interval:
    """The mean of the values and its 95% interval, from a bootstrap that draws
    whole companies.

    values[i] belongs to companies[i]. Questions about one company aren't
    independent, so each resample draws as many companies as there are, with
    replacement, and takes all questions of each company drawn; its mean is over
    those questions. The interval is the 2.5th to 97.5th percentile of the
    resamples' means, and the fixed seed makes it the same on every run.

    For a comparison, pass each question's difference between the two settings,
    variant minus baseline: both ran on the same questions, so the bootstrap is
    paired.
    """
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for value, company in zip(values, companies, strict=True):
        sums[company] += value
        counts[company] += 1
    drawable = list(sums)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        drawn = rng.choices(drawable, k=len(drawable))
        means.append(
            sum(sums[name] for name in drawn) / sum(counts[name] for name in drawn)
        )
    # Cut points at 2.5%, 5%, ..., 97.5%.
    cuts = statistics.quantiles(means, n=40, method="inclusive")
    return Interval(mean=sum(values) / len(values), low=cuts[0], high=cuts[-1])


def percentile(values: Sequence[float], p: int) -> float:
    """The p-th percentile, 1 to 99, such as p50 or p95 of response times.

    Interpolated between the two closest values ("inclusive", as numpy does by
    default); a single value is every percentile.
    """
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]
