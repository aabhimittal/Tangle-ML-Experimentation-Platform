"""Guardrail non-inferiority testing.

The test that matters most here is
`test_underpowered_guardrail_is_inconclusive_not_a_pass`: it pins the
behaviour that separates this from the usual two-sided guardrail check.
"""

import math

import pytest

from tangle.stats.frequentist import welch_ttest
from tangle.stats.guardrails import (
    GuardrailVerdict,
    non_inferiority_test,
    relative_margin_to_absolute,
)


def test_tight_estimate_inside_the_margin_passes():
    result = non_inferiority_test(
        "latency_ms", estimate=1.0, standard_error=0.5, margin=10.0,
        higher_is_better=False,
    )
    assert result.verdict is GuardrailVerdict.PASS
    assert not result.blocks_launch
    assert result.harm == 1.0
    assert result.harm_high < result.margin


def test_clear_breach_fails():
    result = non_inferiority_test(
        "latency_ms", estimate=40.0, standard_error=2.0, margin=10.0,
        higher_is_better=False,
    )
    assert result.verdict is GuardrailVerdict.FAIL
    assert result.breached
    assert result.blocks_launch
    assert result.p_value > 0.95


def test_underpowered_guardrail_is_inconclusive_not_a_pass():
    """The core case. A 3% latency regression measured on 1% of traffic:
    a two-sided test says "not significant", which every dashboard prints
    as green. Non-inferiority says the data cannot rule out a regression
    far past the 1% margin, so the launch should not proceed on it."""
    estimate, se, margin = 3.0, 25.0, 1.0
    result = non_inferiority_test(
        "latency_ms", estimate=estimate, standard_error=se, margin=margin,
        higher_is_better=False,
    )
    two_sided_significant = abs(estimate / se) > 1.96

    assert not two_sided_significant  # the misleading green check
    assert result.verdict is GuardrailVerdict.INCONCLUSIVE
    assert result.blocks_launch
    assert not result.breached


def test_a_real_but_tolerable_regression_still_passes():
    """A regression can be statistically certain and operationally fine.
    Non-inferiority is about the margin, not about zero."""
    result = non_inferiority_test(
        "latency_ms", estimate=2.0, standard_error=0.1, margin=10.0,
        higher_is_better=False,
    )
    assert result.harm_low > 0  # certainly a regression
    assert result.verdict is GuardrailVerdict.PASS


def test_direction_is_respected():
    """The same +2 estimate is harm for latency and a win for
    conversion; only the orientation flag distinguishes them."""
    latency = non_inferiority_test(
        "latency_ms", estimate=2.0, standard_error=0.1, margin=1.0,
        higher_is_better=False,
    )
    conversion = non_inferiority_test(
        "conversion", estimate=2.0, standard_error=0.1, margin=1.0,
        higher_is_better=True,
    )
    assert latency.harm == 2.0
    assert conversion.harm == -2.0
    assert latency.verdict is GuardrailVerdict.FAIL
    assert conversion.verdict is GuardrailVerdict.PASS


def test_an_improvement_on_a_guardrail_passes():
    result = non_inferiority_test(
        "crash_rate", estimate=-0.01, standard_error=0.001, margin=0.005,
        higher_is_better=False,
    )
    assert result.harm < 0
    assert result.verdict is GuardrailVerdict.PASS


def test_no_traffic_is_inconclusive():
    """Zero exposures must not read as a pass."""
    result = non_inferiority_test(
        "latency_ms", estimate=0.0, standard_error=1e6, margin=1.0,
        higher_is_better=False,
    )
    assert result.verdict is GuardrailVerdict.INCONCLUSIVE
    assert result.blocks_launch


def test_more_traffic_resolves_an_inconclusive_verdict():
    """The required-units estimate must actually be enough to flip the
    verdict once that much traffic arrives."""
    variance, harm, margin = 4.0, 0.1, 0.5
    n_now = 100
    se_now = math.sqrt(2 * variance / n_now)
    unresolved = non_inferiority_test(
        "latency_ms", estimate=harm, standard_error=se_now, margin=margin,
        higher_is_better=False, variance=variance,
    )
    assert unresolved.verdict is GuardrailVerdict.INCONCLUSIVE
    required = unresolved.required_units_per_group
    assert required is not None and required > n_now

    se_then = math.sqrt(2 * variance / required)
    resolved = non_inferiority_test(
        "latency_ms", estimate=harm, standard_error=se_then, margin=margin,
        higher_is_better=False, variance=variance,
    )
    assert resolved.verdict is GuardrailVerdict.PASS


def test_no_sample_size_can_rescue_harm_beyond_the_margin():
    """If the point estimate is already worse than the margin, more
    traffic confirms the breach rather than clearing it — so we must not
    promise a sample size that would fix it."""
    result = non_inferiority_test(
        "latency_ms", estimate=5.0, standard_error=4.0, margin=1.0,
        higher_is_better=False, variance=100.0,
    )
    assert result.verdict is GuardrailVerdict.INCONCLUSIVE
    assert result.required_units_per_group is None


def test_zero_margin_demands_strict_non_inferiority():
    """With no tolerance, only a confidently-neutral-or-better result
    passes."""
    neutral = non_inferiority_test(
        "errors", estimate=0.0, standard_error=1.0, margin=0.0,
        higher_is_better=False,
    )
    assert neutral.verdict is GuardrailVerdict.INCONCLUSIVE

    improved = non_inferiority_test(
        "errors", estimate=-5.0, standard_error=1.0, margin=0.0,
        higher_is_better=False,
    )
    assert improved.verdict is GuardrailVerdict.PASS


def test_zero_standard_error_is_decided_by_the_point_estimate():
    exact_pass = non_inferiority_test(
        "errors", estimate=0.5, standard_error=0.0, margin=1.0,
        higher_is_better=False,
    )
    assert exact_pass.verdict is GuardrailVerdict.PASS
    assert exact_pass.p_value == 1.0

    exact_fail = non_inferiority_test(
        "errors", estimate=2.0, standard_error=0.0, margin=1.0,
        higher_is_better=False,
    )
    assert exact_fail.verdict is GuardrailVerdict.FAIL
    assert exact_fail.p_value == 0.0


def test_relative_margin_conversion():
    assert relative_margin_to_absolute(200.0, 0.01) == pytest.approx(2.0)
    assert relative_margin_to_absolute(-200.0, 0.01) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        relative_margin_to_absolute(200.0, -0.01)


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError, match="margin"):
        non_inferiority_test("m", 0.0, 1.0, margin=-1.0)
    with pytest.raises(ValueError, match="standard_error"):
        non_inferiority_test("m", 0.0, -1.0, margin=1.0)


def test_end_to_end_against_a_welch_test():
    """Wire real samples through the same path the analyzer uses."""
    import random

    rng = random.Random(21)
    control = [rng.gauss(100, 15) for _ in range(4000)]
    treatment = [rng.gauss(100.5, 15) for _ in range(4000)]
    fixed = welch_ttest(control, treatment)
    se = (fixed.ci_high - fixed.ci_low) / (2 * 1.959963984540054)

    # Tolerate a 2ms regression: 0.5ms observed is comfortably inside.
    result = non_inferiority_test(
        "latency_ms", fixed.estimate, se, margin=2.0, higher_is_better=False
    )
    assert result.verdict is GuardrailVerdict.PASS
