"""Distribution functions vs. known reference values (scipy-computed)."""

import math

import pytest

from tangle.stats.distributions import (
    betainc,
    chi2_sf,
    gammainc_lower,
    normal_cdf,
    normal_sf,
    t_sf,
)


def test_normal_cdf_known_values():
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-9)
    assert normal_sf(1.6448536269514722) == pytest.approx(0.05, abs=1e-9)


def test_chi2_sf_known_values():
    # scipy.stats.chi2.sf reference values
    assert chi2_sf(3.841458820694124, 1) == pytest.approx(0.05, rel=1e-8)
    assert chi2_sf(5.991464547107979, 2) == pytest.approx(0.05, rel=1e-8)
    assert chi2_sf(0.0, 3) == 1.0
    assert chi2_sf(100.0, 1) < 1e-20


def test_gammainc_bounds():
    assert gammainc_lower(2.5, 0.0) == 0.0
    assert gammainc_lower(2.5, 1000.0) == pytest.approx(1.0, abs=1e-10)


def test_betainc_symmetry_and_bounds():
    assert betainc(2.0, 3.0, 0.0) == 0.0
    assert betainc(2.0, 3.0, 1.0) == 1.0
    x, a, b = 0.3, 2.0, 5.0
    assert betainc(a, b, x) == pytest.approx(1.0 - betainc(b, a, 1.0 - x), abs=1e-10)


def test_t_sf_known_values():
    # scipy.stats.t.sf reference values
    assert t_sf(2.0, 10) == pytest.approx(0.036694, abs=1e-5)
    assert t_sf(1.812461122811676, 10) == pytest.approx(0.05, abs=1e-8)
    assert t_sf(0.0, 5) == pytest.approx(0.5)
    assert t_sf(-2.0, 10) == pytest.approx(1.0 - 0.036694, abs=1e-5)
    # Large df converges to the normal distribution.
    assert t_sf(1.96, 100000) == pytest.approx(normal_sf(1.96), abs=1e-4)


def test_t_sf_invalid_df():
    with pytest.raises(ValueError):
        t_sf(1.0, 0)


def test_extreme_tail_is_finite_and_monotone():
    values = [chi2_sf(x, 1) for x in (1.0, 10.0, 50.0, 200.0)]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert values == sorted(values, reverse=True)
    assert not any(math.isnan(v) for v in values)
