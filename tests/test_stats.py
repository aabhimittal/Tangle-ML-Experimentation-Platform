"""Frequentist tests, SRM, and CUPED on synthetic data."""

import random

import pytest

from tangle.stats.cuped import cuped_adjust
from tangle.stats.frequentist import srm_check, two_proportion_ztest, welch_ttest


def test_welch_null_not_significant():
    rng = random.Random(7)
    a = [rng.gauss(10, 2) for _ in range(2000)]
    b = [rng.gauss(10, 2) for _ in range(2000)]
    result = welch_ttest(a, b)
    assert result.p_value > 0.05
    assert result.ci_low < 0 < result.ci_high


def test_welch_detects_effect():
    rng = random.Random(7)
    a = [rng.gauss(10, 2) for _ in range(2000)]
    b = [rng.gauss(10.5, 2) for _ in range(2000)]
    result = welch_ttest(a, b)
    assert result.p_value < 1e-6
    assert result.significant
    assert result.estimate == pytest.approx(0.5, abs=0.2)


def test_welch_unequal_variances():
    rng = random.Random(3)
    a = [rng.gauss(0, 1) for _ in range(500)]
    b = [rng.gauss(0, 10) for _ in range(500)]
    result = welch_ttest(a, b)
    assert 0.0 <= result.p_value <= 1.0


def test_welch_requires_samples():
    with pytest.raises(ValueError):
        welch_ttest([1.0], [1.0, 2.0])


def test_ztest_null_and_effect():
    null = two_proportion_ztest(500, 5000, 510, 5000)
    assert null.p_value > 0.05
    effect = two_proportion_ztest(500, 5000, 650, 5000)
    assert effect.p_value < 0.001
    assert effect.estimate == pytest.approx(0.03, abs=1e-9)


def test_ztest_empty_group_raises():
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 0, 5, 10)


def test_srm_balanced_passes():
    result = srm_check({"a": 5030, "b": 4970}, {"a": 0.5, "b": 0.5})
    assert not result.mismatch


def test_srm_detects_mismatch():
    # A 5% traffic loss in one arm at this scale must be caught.
    result = srm_check({"a": 5000, "b": 4500}, {"a": 0.5, "b": 0.5})
    assert result.mismatch
    assert result.p_value < 1e-6


def test_srm_empty_is_neutral():
    assert not srm_check({}, {"a": 0.5, "b": 0.5}).mismatch


def test_cuped_reduces_variance():
    rng = random.Random(11)
    n = 4000
    # Y strongly correlated with pre-period covariate X.
    x_c = [rng.gauss(50, 10) for _ in range(n)]
    x_t = [rng.gauss(50, 10) for _ in range(n)]
    y_c = [x + rng.gauss(0, 5) for x in x_c]
    y_t = [x + 1.0 + rng.gauss(0, 5) for x in x_t]  # true effect = 1.0

    raw = welch_ttest(y_c, y_t)
    adj_c, adj_t = cuped_adjust(y_c, x_c, y_t, x_t)
    adjusted = welch_ttest(adj_c, adj_t)

    # Effect estimate is preserved, CI shrinks dramatically.
    assert adjusted.estimate == pytest.approx(1.0, abs=0.5)
    raw_width = raw.ci_high - raw.ci_low
    adj_width = adjusted.ci_high - adjusted.ci_low
    assert adj_width < raw_width * 0.6
    assert adjusted.p_value < raw.p_value


def test_cuped_no_signal_is_noop_safe():
    y_c, y_t = [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]
    adj_c, adj_t = cuped_adjust(y_c, [5.0, 5.0, 5.0], y_t, [5.0, 5.0, 5.0])
    assert adj_c == y_c and adj_t == y_t
