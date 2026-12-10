"""Statistics for the evaluation reports: intervals that draw whole companies,
percentiles, and Cohen's kappa."""

import random
import statistics
from collections import Counter, defaultdict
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


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa of two raters' labels, one pair per item: their agreement
    beyond what their label shares would give by chance.

    None if chance alone gives full agreement, as when both raters used one
    and the same label for every item, or for no items.
    """
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first = Counter(a for a, _ in pairs)
    second = Counter(b for _, b in pairs)
    expected = sum(first[label] * second[label] for label in first) / n**2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def kappa_interval(
    pairs: Sequence[tuple[str, str]],
    companies: Sequence[str],
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[Interval | None, int]:
    """Cohen's kappa and its 95% interval from a bootstrap that draws whole
    companies, as `interval` does; and the number of resamples skipped.

    pairs[i] belongs to companies[i]. A resample whose kappa is None is
    skipped. None if kappa itself is None, or every resample was skipped.
    """
    estimate = cohen_kappa(pairs)
    if estimate is None:
        return None, 0
    by_company: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pair, company in zip(pairs, companies, strict=True):
        by_company[company].append(pair)
    drawable = list(by_company)
    rng = random.Random(seed)
    kappas = []
    for _ in range(resamples):
        drawn = rng.choices(drawable, k=len(drawable))
        kappa = cohen_kappa([pair for name in drawn for pair in by_company[name]])
        if kappa is not None:
            kappas.append(kappa)
    skipped = resamples - len(kappas)
    if len(kappas) < 2:
        return None, skipped
    cuts = statistics.quantiles(kappas, n=40, method="inclusive")
    return Interval(mean=estimate, low=cuts[0], high=cuts[-1]), skipped
