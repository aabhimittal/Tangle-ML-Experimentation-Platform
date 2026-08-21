"""Bayesian decision metrics, validated against Monte Carlo."""

import math
import random

import pytest

from tangle.stats.bayesian import (
    _beta_inequality,
    beta_binomial_decision,
    normal_decision,
)


def _monte_carlo_prob(a_c, b_c, a_t, b_t, draws=120_000, seed=17):
    """P(treatment > control) by sampling both posteriors directly."""
    rng = random.Random(seed)
    wins = sum(
        1
        for _ in range(draws)
        if rng.betavariate(a_t, b_t) > rng.betavariate(a_c, b_c)
    )
    return wins / draws


def test_beta_inequality_analytic_cases():
    # Beta(1,1) vs Beta(1,1): two uniforms, so exactly a coin flip.
    assert _beta_inequality(1, 1, 1, 1) == pytest.approx(0.5)
    # Beta(2,1) has density 2x, so P(X > U) = int 2x*x dx = 2/3.
    assert _beta_inequality(2, 1, 1, 1) == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    "successes_c,n_c,successes_t,n_t",
    [
        (50, 1000, 60, 1000),
        (60, 1000, 50, 1000),  # exercises the mirrored sum direction
        (200, 2000, 230, 2000),
        (3, 50, 7, 50),
        (0, 100, 5, 100),
    ],
)
def test_exact_probability_matches_monte_carlo(successes_c, n_c, successes_t, n_t):
    result = beta_binomial_decision(successes_c, n_c, successes_t, n_t)
    reference = _monte_carlo_prob(
        successes_c + 1, n_c - successes_c + 1, successes_t + 1, n_t - successes_t + 1
    )
    assert result.exact
    assert result.prob_treatment_better == pytest.approx(reference, abs=0.005)


def test_identical_data_is_a_coin_flip():
    result = beta_binomial_decision(50, 100, 50, 100)
    assert result.prob_treatment_better == pytest.approx(0.5, abs=1e-9)
    assert result.expected_loss_ship == pytest.approx(result.expected_loss_keep)
    assert result.diff_mean == pytest.approx(0.0)


def test_expected_loss_identity():
    """E[max(0, -D)] - E[max(0, D)] == -E[D] for any posterior: the two
    regrets must differ by exactly the estimated effect, which catches
    sign errors in either loss."""
    for args in [(50, 1000, 60, 1000), (5, 80, 2, 90), (400, 900, 500, 1000)]:
        result = beta_binomial_decision(*args)
        assert result.expected_loss_ship - result.expected_loss_keep == pytest.approx(
            -result.diff_mean, abs=1e-12
        )


def test_expected_loss_falls_as_evidence_accumulates():
    """Same 20% relative lift at three sample sizes: the risk of shipping
    collapses as the posterior tightens. This is the quantity a launch
    rule should key on — the effect size never changed."""
    losses = [
        beta_binomial_decision(n // 10, n, int(n * 0.12), n).expected_loss_ship
        for n in (200, 2_000, 20_000)
    ]
    assert losses[0] > losses[1] > losses[2]
    assert losses[2] < 1e-4


def test_a_big_noisy_win_can_be_riskier_than_a_small_certain_one():
    """Two comparisons with similar evidence strength but very different
    downside: expected loss separates them, a p-value does not."""
    noisy = beta_binomial_decision(20, 200, 32, 200)
    certain = beta_binomial_decision(2_000, 20_000, 2_120, 20_000)
    assert noisy.diff_mean > certain.diff_mean  # bigger measured lift
    assert noisy.expected_loss_ship > 10 * certain.expected_loss_ship


def test_zero_and_total_conversion_edges():
    """Metrics that nobody or everybody triggers must not divide by zero
    or fall out of [0, 1]."""
    none_at_all = beta_binomial_decision(0, 500, 0, 500)
    assert none_at_all.prob_treatment_better == pytest.approx(0.5, abs=1e-6)

    everyone = beta_binomial_decision(500, 500, 500, 500)
    assert everyone.prob_treatment_better == pytest.approx(0.5, abs=1e-6)

    one_sided = beta_binomial_decision(0, 500, 30, 500)
    assert one_sided.prob_treatment_better > 0.999
    assert 0.0 <= one_sided.prob_treatment_better <= 1.0


def test_empty_experiment_falls_back_to_the_prior():
    result = beta_binomial_decision(0, 0, 0, 0)
    assert result.prob_treatment_better == pytest.approx(0.5)
    assert result.control_mean == pytest.approx(0.5)


def test_large_counts_stay_finite_and_ordered():
    """A million units per arm: the exact sum is skipped, but the answer
    must stay sane rather than overflowing or clipping to 1."""
    result = beta_binomial_decision(50_000, 1_000_000, 51_000, 1_000_000)
    assert not result.exact
    assert 0.99 < result.prob_treatment_better < 1.0
    assert math.isfinite(result.expected_loss_ship)
    assert result.expected_loss_ship < 1e-5


def test_probability_agrees_with_the_frequentist_reading():
    """With a flat prior and decent n, P(treatment better) should line up
    with one minus half the two-sided p-value."""
    from tangle.stats.frequentist import two_proportion_ztest

    result = beta_binomial_decision(500, 5_000, 560, 5_000)
    frequentist = two_proportion_ztest(500, 5_000, 560, 5_000)
    assert result.prob_treatment_better == pytest.approx(
        1.0 - frequentist.p_value / 2.0, abs=0.01
    )


def test_credible_interval_brackets_the_estimate():
    result = beta_binomial_decision(300, 3_000, 360, 3_000)
    assert result.credible_low < result.diff_mean < result.credible_high
    wider = beta_binomial_decision(300, 3_000, 360, 3_000, credible_mass=0.99)
    assert wider.credible_low < result.credible_low
    assert wider.credible_high > result.credible_high


def test_priors_move_the_answer_when_data_is_thin():
    flat = beta_binomial_decision(1, 10, 3, 10)
    skeptical = beta_binomial_decision(1, 10, 3, 10, prior_alpha=50, prior_beta=50)
    assert skeptical.prob_treatment_better < flat.prob_treatment_better


def test_invalid_conversion_inputs_rejected():
    with pytest.raises(ValueError, match="within"):
        beta_binomial_decision(11, 10, 5, 10)
    with pytest.raises(ValueError, match="within"):
        beta_binomial_decision(-1, 10, 5, 10)
    with pytest.raises(ValueError, match="sample sizes"):
        beta_binomial_decision(0, -5, 0, 10)
    with pytest.raises(ValueError, match="prior"):
        beta_binomial_decision(1, 10, 2, 10, prior_alpha=0)


def test_normal_decision_matches_the_conversion_case_at_scale():
    """A conversion metric is Bernoulli, so the continuous machinery must
    reproduce the Beta answer once n is large."""
    n = 20_000
    p_c, p_t = 0.10, 0.11
    beta_result = beta_binomial_decision(int(p_c * n), n, int(p_t * n), n)
    normal_result = normal_decision(
        p_c, p_c * (1 - p_c), n, p_t, p_t * (1 - p_t), n
    )
    assert normal_result.prob_treatment_better == pytest.approx(
        beta_result.prob_treatment_better, abs=0.01
    )


def test_normal_decision_zero_variance():
    identical = normal_decision(5.0, 0.0, 10, 5.0, 0.0, 10)
    assert identical.prob_treatment_better == pytest.approx(0.5)
    better = normal_decision(5.0, 0.0, 10, 6.0, 0.0, 10)
    assert better.prob_treatment_better == 1.0


def test_normal_decision_rejects_bad_inputs():
    with pytest.raises(ValueError, match="sample sizes"):
        normal_decision(1.0, 1.0, 0, 1.0, 1.0, 5)
    with pytest.raises(ValueError, match="variances"):
        normal_decision(1.0, -1.0, 5, 1.0, 1.0, 5)


def test_decisive_applies_the_loss_threshold():
    result = beta_binomial_decision(1_000, 10_000, 1_200, 10_000)
    assert result.decisive(loss_threshold=0.001)
    assert not result.decisive(loss_threshold=1e-12)
