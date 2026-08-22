"""Ratio metrics analyzed with the delta method.

The single most common way an experiment platform reports a wrong p-value
is the *analysis unit mismatch*: randomization happens on users, but the
metric is a ratio whose denominator counts something else — clicks per
impression, items per order, revenue per session. Two naive approaches
both fail:

  - Treating each event as an independent observation ignores that events
    from one user are correlated. The variance is understated, often by
    2-5x, and everything looks significant.
  - Averaging each user's own ratio changes the estimand (it weights a
    user with 1 impression the same as one with 1000) and blows up when
    a user's denominator is zero.

The correct treatment keeps the user as the unit of analysis and uses the
delta method on the ratio of two per-user means. For R = E[N]/E[D],

    Var(R) ~= (Var(N) - 2*R*Cov(N, D) + R^2*Var(D)) / (n * E[D]^2)

which is a per-user variance and therefore respects the clustering. The
difference of two independent groups' ratios then gets the usual z-test.

See Deng et al., "Applying the Delta Method in Metric Analytics" (2018).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tangle.stats.distributions import normal_sf
from tangle.stats.frequentist import TestResult

_Z_975 = 1.959963984540054


@dataclass
class RatioEstimate:
    """A ratio metric summarized on the randomization unit."""

    ratio: float
    variance: float  # delta-method variance of the ratio estimate itself
    units: int
    numerator_total: float
    denominator_total: float

    @property
    def standard_error(self) -> float:
        return math.sqrt(self.variance)


def _mean_var_cov(
    xs: list[float], ys: list[float]
) -> tuple[float, float, float, float, float]:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    if n < 2:
        return mean_x, mean_y, 0.0, 0.0, 0.0
    var_x = sum((v - mean_x) ** 2 for v in xs) / (n - 1)
    var_y = sum((v - mean_y) ** 2 for v in ys) / (n - 1)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(xs, ys)) / (n - 1)
    return mean_x, mean_y, var_x, var_y, cov


def ratio_estimate(
    numerators: list[float], denominators: list[float]
) -> RatioEstimate:
    """Delta-method estimate of sum(numerators) / sum(denominators).

    Both lists are indexed by randomization unit. Units with a zero
    denominator are kept: they contribute no denominator mass but they do
    carry information about the variance, and silently dropping them
    would change the estimand.
    """
    if len(numerators) != len(denominators):
        raise ValueError("numerator and denominator lists must align per unit")
    n = len(numerators)
    if n < 2:
        raise ValueError("ratio_estimate needs at least 2 units")
    total_d = sum(denominators)
    if total_d <= 0:
        raise ValueError("ratio is undefined when the denominator total is 0")

    mean_n, mean_d, var_n, var_d, cov = _mean_var_cov(numerators, denominators)
    ratio = sum(numerators) / total_d
    variance = (
        var_n - 2.0 * ratio * cov + ratio * ratio * var_d
    ) / (n * mean_d * mean_d)
    # Float cancellation can push a near-zero variance slightly negative.
    variance = max(variance, 0.0)
    return RatioEstimate(
        ratio=ratio,
        variance=variance,
        units=n,
        numerator_total=sum(numerators),
        denominator_total=total_d,
    )


def ratio_test(
    numerators_c: list[float],
    denominators_c: list[float],
    numerators_t: list[float],
    denominators_t: list[float],
) -> TestResult:
    """Two-sample z-test on the difference of two ratio metrics."""
    est_c = ratio_estimate(numerators_c, denominators_c)
    est_t = ratio_estimate(numerators_t, denominators_t)
    diff = est_t.ratio - est_c.ratio
    se_sq = est_c.variance + est_t.variance
    if se_sq <= 0:
        return TestResult(diff, diff, diff, 1.0 if diff == 0 else 0.0, 0.0)
    se = math.sqrt(se_sq)
    z = diff / se
    half = _Z_975 * se
    return TestResult(diff, diff - half, diff + half, min(2.0 * normal_sf(abs(z)), 1.0), z)


def naive_pooled_se(numerator_total: float, denominator_total: float) -> float:
    """SE you would get by pretending every denominator event is an
    independent Bernoulli trial.

    Exposed for diagnostics only: comparing it against the delta-method SE
    gives the variance inflation factor caused by clustering, which is the
    number to show anyone who asks why their old dashboard was so much
    more confident.
    """
    if denominator_total <= 0:
        raise ValueError("denominator total must be > 0")
    p = numerator_total / denominator_total
    return math.sqrt(max(p * (1.0 - p), 0.0) / denominator_total)
