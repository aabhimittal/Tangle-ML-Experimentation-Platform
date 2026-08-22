"""Percentiles, winsorization, and heavy-tail diagnostics."""

import pytest

from tangle.stats.robust import (
    diagnose,
    percentile,
    winsorize,
    winsorize_groups,
)


def test_percentile_matches_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 100.0) == 4.0
    assert percentile(values, 50.0) == pytest.approx(2.5)
    assert percentile(values, 25.0) == pytest.approx(1.75)


def test_percentile_is_order_independent():
    assert percentile([9.0, 1.0, 5.0], 50.0) == percentile([1.0, 5.0, 9.0], 50.0)


def test_percentile_single_value():
    assert percentile([7.0], 0.0) == 7.0
    assert percentile([7.0], 99.0) == 7.0


def test_percentile_all_identical():
    assert percentile([3.0] * 50, 99.0) == 3.0


def test_percentile_rejects_empty_and_out_of_range():
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50.0)
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        percentile([1.0], 101.0)


def test_winsorize_caps_only_the_upper_tail():
    assert winsorize([1.0, 5.0, 100.0], 10.0) == [1.0, 5.0, 10.0]


def test_pooled_cap_is_identical_for_both_groups():
    """The structural guarantee: one threshold, so both groups undergo
    exactly the same transform and the difference in means stays an
    unbiased estimate of the effect on the winsorized metric."""
    control = [1.0] * 99 + [500.0]
    treatment = [1.0] * 99 + [90000.0]
    capped_c, capped_t, cap = winsorize_groups(control, treatment, 99.0)
    assert max(capped_c) == cap
    assert max(capped_t) == cap
    assert cap < 500.0


def test_per_group_capping_leaves_the_groups_on_different_scales():
    """Capping each group at its own percentile applies a *different*
    function to each group. Here the treatment's whale survives at 180x
    the control's cap, so the measured difference is an artifact of the
    two thresholds rather than of the treatment."""
    control = [1.0] * 99 + [500.0]
    treatment = [1.0] * 99 + [90000.0]

    cap_c = percentile(control, 99.0)
    cap_t = percentile(treatment, 99.0)
    per_group_diff = (
        sum(winsorize(treatment, cap_t)) / len(treatment)
        - sum(winsorize(control, cap_c)) / len(control)
    )

    capped_c, capped_t, _ = winsorize_groups(control, treatment, 99.0)
    pooled_diff = sum(capped_t) / len(capped_t) - sum(capped_c) / len(capped_c)

    assert cap_t > 100 * cap_c
    assert abs(pooled_diff) < 1.0
    assert per_group_diff > 100 * abs(pooled_diff)


def test_winsorize_groups_handles_unequal_sizes():
    """A 90/10 ramp is the normal case, not the exception."""
    control = [float(i) for i in range(2000)]
    treatment = [float(i) for i in range(200)]
    capped_c, capped_t, cap = winsorize_groups(control, treatment, 99.0)
    assert len(capped_c) == 2000
    assert len(capped_t) == 200
    assert all(v <= cap for v in capped_c + capped_t)


def test_winsorize_groups_rejects_empty_input():
    with pytest.raises(ValueError):
        winsorize_groups([], [], 99.0)


def test_diagnose_flags_a_whale():
    values = [1.0] * 999 + [50000.0]
    report = diagnose(values)
    assert report.units == 1000
    assert report.max_value == 50000.0
    assert report.top_unit_share > 0.97
    assert report.heavy_tailed


def test_diagnose_on_a_well_behaved_metric():
    report = diagnose([10.0] * 1000)
    assert report.top_unit_share == pytest.approx(0.001)
    assert not report.heavy_tailed


def test_diagnose_reports_the_mass_a_cap_removes():
    values = [1.0] * 99 + [1000.0]
    report = diagnose(values, cap=10.0)
    assert report.capped_units == 1
    assert report.mass_removed == pytest.approx(990.0 / 1099.0)


def test_diagnose_on_empty_and_all_zero_samples():
    """An experiment can legitimately have a metric nobody triggered;
    that must not divide by a zero total."""
    empty = diagnose([])
    assert empty.units == 0
    assert not empty.heavy_tailed

    zeros = diagnose([0.0] * 100, cap=5.0)
    assert zeros.top_unit_share == 0.0
    assert zeros.mass_removed == 0.0
    assert not zeros.heavy_tailed
