"""Ratio metrics and the delta method.

The headline test here is `test_delta_method_ci_covers_while_naive_undercovers`:
it demonstrates in simulation the exact failure the module exists to
prevent — event-level variance on a user-randomized experiment produces
95% intervals that cover the truth about two thirds of the time.
"""

import math
import random

import pytest

from tangle.stats.ratio import (
    naive_pooled_se,
    ratio_estimate,
    ratio_test,
)

_Z = 1.959963984540054


def _clustered(rng, n, base_rate, spread=0.18, max_impressions=30):
    """Users with many impressions each and heterogeneous click rates —
    the structure that makes event-level variance wrong."""
    numerators, denominators = [], []
    for _ in range(n):
        impressions = rng.randint(1, max_impressions)
        rate = min(0.95, max(0.005, rng.gauss(base_rate, spread)))
        numerators.append(sum(1 for _ in range(impressions) if rng.random() < rate))
        denominators.append(impressions)
    return numerators, denominators


def test_point_estimate_is_the_pooled_ratio():
    est = ratio_estimate([1.0, 2.0, 0.0, 5.0], [4.0, 4.0, 2.0, 10.0])
    assert est.ratio == pytest.approx(8.0 / 20.0)
    assert est.numerator_total == 8.0
    assert est.denominator_total == 20.0
    assert est.units == 4


def test_units_with_zero_denominators_are_kept():
    """A user with no impressions still exists; dropping such units
    silently changes the population being measured."""
    est = ratio_estimate([0.0, 3.0, 0.0], [0.0, 6.0, 0.0])
    assert est.ratio == pytest.approx(0.5)
    assert est.units == 3
    assert est.variance >= 0.0


def test_zero_total_denominator_is_an_error():
    with pytest.raises(ValueError, match="denominator total"):
        ratio_estimate([0.0, 0.0], [0.0, 0.0])


def test_misaligned_inputs_rejected():
    with pytest.raises(ValueError, match="align"):
        ratio_estimate([1.0, 2.0], [1.0])


def test_single_unit_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        ratio_estimate([1.0], [2.0])


def test_constant_per_unit_ratio_has_zero_variance():
    """Every unit clicks exactly half its impressions: the ratio is known
    exactly, so the delta-method variance must collapse to zero rather
    than going slightly negative through float cancellation."""
    est = ratio_estimate([2.0, 5.0, 10.0, 1.0], [4.0, 10.0, 20.0, 2.0])
    assert est.ratio == pytest.approx(0.5)
    assert est.variance == 0.0
    assert est.standard_error == 0.0


def test_identical_groups_are_not_significant():
    values = [3.0, 1.0, 7.0, 2.0, 5.0, 0.0]
    denominators = [10.0, 4.0, 12.0, 8.0, 9.0, 3.0]
    result = ratio_test(values, denominators, values, denominators)
    assert result.estimate == pytest.approx(0.0)
    assert result.p_value == 1.0
    assert not result.significant


def test_clustering_inflates_variance_over_the_naive_estimate():
    """The number to show anyone defending an event-level dashboard."""
    rng = random.Random(0)
    numerators, denominators = _clustered(rng, 3000, 0.30)
    est = ratio_estimate(numerators, denominators)
    naive = naive_pooled_se(est.numerator_total, est.denominator_total)
    inflation = (est.standard_error / naive) ** 2
    assert inflation > 2.0


def test_delta_method_ci_covers_while_naive_undercovers():
    """Repeated A/A experiments: the delta-method interval hits its
    nominal coverage; the event-level interval misses the truth far more
    often than 5% of the time, which is how clustered metrics generate a
    steady drip of false winners."""
    rng = random.Random(99)
    sims, n = 300, 400
    delta_covered = naive_covered = 0
    for _ in range(sims):
        n_c, d_c = _clustered(rng, n, 0.30)
        n_t, d_t = _clustered(rng, n, 0.30)
        result = ratio_test(n_c, d_c, n_t, d_t)
        if result.ci_low <= 0.0 <= result.ci_high:
            delta_covered += 1
        est_c, est_t = ratio_estimate(n_c, d_c), ratio_estimate(n_t, d_t)
        naive_se = math.hypot(
            naive_pooled_se(est_c.numerator_total, est_c.denominator_total),
            naive_pooled_se(est_t.numerator_total, est_t.denominator_total),
        )
        if abs(est_t.ratio - est_c.ratio) <= _Z * naive_se:
            naive_covered += 1

    assert delta_covered / sims > 0.90
    assert naive_covered / sims < 0.80


def test_detects_a_real_ratio_effect():
    rng = random.Random(5)
    n_c, d_c = _clustered(rng, 4000, 0.30)
    n_t, d_t = _clustered(rng, 4000, 0.36)
    result = ratio_test(n_c, d_c, n_t, d_t)
    assert result.significant
    assert result.estimate > 0
    assert result.ci_low > 0


def test_denominator_far_larger_than_numerator_is_stable():
    """Rare-event ratios (purchases per pageview) keep the variance
    positive and the interval finite."""
    rng = random.Random(3)
    numerators = [float(rng.random() < 0.001) for _ in range(2000)]
    denominators = [float(rng.randint(50, 200)) for _ in range(2000)]
    est = ratio_estimate(numerators, denominators)
    assert est.ratio < 0.001
    assert est.variance > 0
    assert math.isfinite(est.standard_error)


def test_naive_pooled_se_requires_a_denominator():
    with pytest.raises(ValueError):
        naive_pooled_se(0.0, 0.0)
