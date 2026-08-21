"""Normal quantiles, sample sizing, and minimum detectable effect."""

import math

import pytest

from tangle.stats.distributions import normal_cdf, normal_ppf
from tangle.stats.power import (
    achieved_power,
    mde,
    relative_mde,
    sample_size,
    sample_size_proportion,
)


def test_normal_ppf_known_quantiles():
    assert normal_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-12)
    assert normal_ppf(0.995) == pytest.approx(2.5758293035489004, abs=1e-12)
    assert normal_ppf(0.95) == pytest.approx(1.6448536269514722, abs=1e-12)
    assert normal_ppf(0.8) == pytest.approx(0.8416212335729143, abs=1e-12)
    assert normal_ppf(0.5) == pytest.approx(0.0, abs=1e-15)


def test_normal_ppf_inverts_the_cdf_across_the_whole_range():
    """Including the far tails, where the rational approximation switches
    branches and an unrefined implementation loses several digits."""
    for p in (1e-12, 1e-9, 1e-6, 0.001, 0.02, 0.5, 0.98, 0.999, 1 - 1e-9):
        assert normal_cdf(normal_ppf(p)) == pytest.approx(p, rel=1e-9, abs=1e-15)


def test_normal_ppf_is_antisymmetric():
    for p in (0.01, 0.2, 0.4):
        assert normal_ppf(p) == pytest.approx(-normal_ppf(1.0 - p), abs=1e-12)


def test_normal_ppf_domain():
    for bad in (0.0, 1.0, -0.5, 2.0):
        with pytest.raises(ValueError):
            normal_ppf(bad)


def test_sample_size_proportion_matches_standard_calculators():
    """10% baseline, 5% relative lift, 80% power, alpha 0.05 — the
    canonical worked example, ~58k per arm."""
    plan = sample_size_proportion(0.10, 0.05)
    assert plan.n_control == pytest.approx(57764, rel=0.01)
    assert plan.n_treatment == plan.n_control
    assert plan.total == 2 * plan.n_control
    assert plan.absolute_effect == pytest.approx(0.005)
    assert plan.relative_effect == pytest.approx(0.05)


def test_sample_size_scales_with_the_inverse_square_of_the_effect():
    small = sample_size_proportion(0.10, 0.02).n_control
    large = sample_size_proportion(0.10, 0.04).n_control
    assert small / large == pytest.approx(4.0, rel=0.02)


def test_more_power_costs_more_traffic():
    assert (
        sample_size_proportion(0.1, 0.05, power=0.9).n_control
        > sample_size_proportion(0.1, 0.05, power=0.8).n_control
    )


def test_unequal_allocation_costs_more_total_traffic():
    """A 90/10 split needs far more total units than 50/50 for the same
    resolution — the reason a cautious ramp is statistically expensive."""
    balanced = sample_size_proportion(0.1, 0.05, allocation_ratio=1.0)
    lopsided = sample_size_proportion(0.1, 0.05, allocation_ratio=1 / 9)
    assert lopsided.total > 2 * balanced.total


def test_sample_size_rejects_impossible_plans():
    with pytest.raises(ValueError, match="zero effect"):
        sample_size_proportion(0.1, 0.0)
    with pytest.raises(ValueError, match="baseline_rate"):
        sample_size_proportion(0.0, 0.05)
    with pytest.raises(ValueError, match="baseline_rate"):
        sample_size_proportion(1.0, 0.05)
    with pytest.raises(ValueError, match="inside"):
        # A 200% lift on a 60% baseline would need a rate above 1.
        sample_size_proportion(0.6, 2.0)
    with pytest.raises(ValueError, match="alpha"):
        sample_size(1.0, 0.1, alpha=0.0)
    with pytest.raises(ValueError, match="power"):
        sample_size(1.0, 0.1, power=1.0)
    with pytest.raises(ValueError, match="allocation_ratio"):
        sample_size(1.0, 0.1, allocation_ratio=0.0)


def test_mde_and_sample_size_are_inverses():
    plan = sample_size_proportion(0.10, 0.05)
    variance = 0.1025 * (1 - 0.1025)
    detectable = mde(variance, plan.n_control, plan.n_treatment)
    assert detectable == pytest.approx(plan.absolute_effect, rel=0.01)


def test_mde_shrinks_with_the_square_root_of_traffic():
    small = mde(1.0, 1000, 1000)
    big = mde(1.0, 4000, 4000)
    assert small / big == pytest.approx(2.0, rel=1e-6)


def test_mde_of_a_constant_metric_is_zero():
    assert mde(0.0, 100, 100) == 0.0


def test_mde_requires_units():
    with pytest.raises(ValueError, match="sample sizes"):
        mde(1.0, 0, 100)


def test_relative_mde_needs_a_nonzero_baseline():
    assert relative_mde(1.0, 0.0, 100, 100) is None
    assert relative_mde(1.0, 2.0, 100, 100) == pytest.approx(
        mde(1.0, 100, 100) / 2.0
    )


def test_achieved_power_rises_with_sample_size():
    """The honest reading of a null result: at n=100 an effect this size
    was undetectable, so 'no difference' was never on the table."""
    variance, effect = 1.0, 0.1
    weak = achieved_power(effect, math.sqrt(2 * variance / 100))
    strong = achieved_power(effect, math.sqrt(2 * variance / 100000))
    assert weak < 0.2
    assert strong > 0.99


def test_achieved_power_at_the_design_point_is_the_design_power():
    plan = sample_size_proportion(0.10, 0.05, power=0.8)
    variance = 0.1025 * (1 - 0.1025)
    se = math.sqrt(variance * (1 / plan.n_control + 1 / plan.n_treatment))
    assert achieved_power(plan.absolute_effect, se) == pytest.approx(0.8, abs=0.01)


def test_achieved_power_degenerate_cases():
    assert achieved_power(0.5, 0.0) == 1.0
    assert achieved_power(0.0, 0.0) == 0.0
