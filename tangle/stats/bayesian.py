"""Bayesian decision metrics: P(better) and expected loss.

A p-value answers "would data this extreme be surprising if the variants
were identical?". Nobody actually wants to know that. The decision
questions are:

    How likely is it that treatment is better?
    If I ship treatment and I am wrong, how much do I lose?

The second is `expected_loss` — the posterior-expected regret of
shipping, E[max(0, control - treatment)]. It is the quantity that makes a
launch rule sensible: "ship when the expected loss is below 0.1% of
baseline" bounds the damage of a wrong call, whereas "ship when p < 0.05"
says nothing about magnitude. A tiny-but-certain win and a huge-but-noisy
win can share a p-value; they have very different expected losses.

Conversion metrics use conjugate Beta posteriors (Beta(1, 1) prior by
default = uniform). P(treatment > control) is computed exactly via the
closed-form Beta inequality when the counts are small enough for the sum
to be cheap, and via a normal approximation to the posteriors otherwise —
at those counts the two agree to far more digits than anyone acts on.

Expected loss always uses the normal approximation to the posterior
difference, which has the closed form

    E[max(0, D)] = mu * Phi(mu / sigma) + sigma * phi(mu / sigma),  D ~ N(mu, sigma^2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tangle.stats.distributions import (
    log_beta,
    normal_cdf,
    normal_pdf,
    normal_ppf,
)

# Above this many successes the exact sum stops being worth its cost and
# the normal approximation to a Beta posterior is accurate to ~1e-6.
_EXACT_LIMIT = 4000


@dataclass
class BayesianResult:
    """Posterior summary of a treatment-vs-control comparison."""

    prob_treatment_better: float
    expected_loss_ship: float  # regret from shipping treatment if it is worse
    expected_loss_keep: float  # regret from keeping control if it is worse
    control_mean: float
    treatment_mean: float
    diff_mean: float
    credible_low: float
    credible_high: float
    exact: bool  # was P(better) computed exactly or by normal approximation?

    def decisive(self, loss_threshold: float) -> bool:
        """Is the risk of shipping small enough to act on?"""
        return self.expected_loss_ship <= loss_threshold


def _beta_moments(alpha: float, beta: float) -> tuple[float, float]:
    total = alpha + beta
    mean = alpha / total
    var = alpha * beta / (total * total * (total + 1.0))
    return mean, var


def _beta_inequality(
    a_x: int, b_x: float, a_y: float, b_y: float
) -> float:
    """P(X > Y) for X ~ Beta(a_x, b_x), Y ~ Beta(a_y, b_y), a_x a positive
    integer. Closed form (Cook, "Exact Calculation of Beta Inequalities"):

        sum_{i=0}^{a_x - 1} B(a_y + i, b_x + b_y)
                            / ( (b_x + i) * B(1 + i, b_x) * B(a_y, b_y) )

    Summed in log space: at experiment-scale counts the individual beta
    functions underflow long before the terms themselves do.
    """
    log_norm = log_beta(a_y, b_y)
    total = 0.0
    for i in range(a_x):
        log_term = (
            log_beta(a_y + i, b_x + b_y)
            - math.log(b_x + i)
            - log_beta(1.0 + i, b_x)
            - log_norm
        )
        total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def _normal_expected_loss(mu: float, sigma: float) -> float:
    """E[max(0, D)] for D ~ N(mu, sigma^2)."""
    if sigma <= 0:
        return max(0.0, mu)
    z = mu / sigma
    return mu * normal_cdf(z) + sigma * normal_pdf(z)


def _summarize(
    mean_c: float,
    var_c: float,
    mean_t: float,
    var_t: float,
    prob_better: float,
    exact: bool,
    credible_mass: float,
) -> BayesianResult:
    diff = mean_t - mean_c
    sigma = math.sqrt(max(var_c + var_t, 0.0))
    z = normal_ppf(0.5 + credible_mass / 2.0)
    return BayesianResult(
        prob_treatment_better=prob_better,
        # Shipping treatment hurts when control was actually better.
        expected_loss_ship=_normal_expected_loss(-diff, sigma),
        expected_loss_keep=_normal_expected_loss(diff, sigma),
        control_mean=mean_c,
        treatment_mean=mean_t,
        diff_mean=diff,
        credible_low=diff - z * sigma,
        credible_high=diff + z * sigma,
        exact=exact,
    )


def beta_binomial_decision(
    successes_c: int,
    n_c: int,
    successes_t: int,
    n_t: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    credible_mass: float = 0.95,
) -> BayesianResult:
    """Posterior decision summary for a conversion metric."""
    if n_c < 0 or n_t < 0:
        raise ValueError("sample sizes must be >= 0")
    if not (0 <= successes_c <= n_c) or not (0 <= successes_t <= n_t):
        raise ValueError("successes must be within [0, n]")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("prior parameters must be > 0")

    a_c = successes_c + prior_alpha
    b_c = n_c - successes_c + prior_beta
    a_t = successes_t + prior_alpha
    b_t = n_t - successes_t + prior_beta

    mean_c, var_c = _beta_moments(a_c, b_c)
    mean_t, var_t = _beta_moments(a_t, b_t)

    # The exact sum costs one term per unit of its first argument, so sum
    # over whichever side is cheaper: P(X > Y) = 1 - P(Y > X), the
    # posteriors being continuous.
    exact = False
    treatment_terms = int(a_t) if a_t == int(a_t) else None
    control_terms = int(a_c) if a_c == int(a_c) else None
    cheapest = min(
        (t for t in (treatment_terms, control_terms) if t is not None),
        default=None,
    )
    if cheapest is not None and cheapest <= _EXACT_LIMIT:
        exact = True
        if treatment_terms == cheapest:
            prob = _beta_inequality(treatment_terms, b_t, a_c, b_c)
        else:
            prob = 1.0 - _beta_inequality(control_terms, b_c, a_t, b_t)
    else:
        sigma = math.sqrt(var_c + var_t)
        prob = normal_cdf((mean_t - mean_c) / sigma) if sigma > 0 else 0.5
    return _summarize(
        mean_c, var_c, mean_t, var_t, prob, exact, credible_mass
    )


def normal_decision(
    mean_c: float,
    variance_c: float,
    n_c: int,
    mean_t: float,
    variance_t: float,
    n_t: int,
    credible_mass: float = 0.95,
) -> BayesianResult:
    """Posterior decision summary for a continuous metric.

    With a flat prior on the mean and n large enough for the CLT, the
    posterior over each group's mean is N(sample mean, s^2 / n) — the
    Bayesian and frequentist intervals coincide, but the decision
    quantities (P(better), expected loss) are only available from the
    posterior.
    """
    if n_c < 1 or n_t < 1:
        raise ValueError("sample sizes must be >= 1")
    if variance_c < 0 or variance_t < 0:
        raise ValueError("variances must be >= 0")
    post_var_c = variance_c / n_c
    post_var_t = variance_t / n_t
    sigma = math.sqrt(post_var_c + post_var_t)
    if sigma > 0:
        prob = normal_cdf((mean_t - mean_c) / sigma)
    else:
        prob = 1.0 if mean_t > mean_c else (0.0 if mean_t < mean_c else 0.5)
    return _summarize(
        mean_c, post_var_c, mean_t, post_var_t, prob, False, credible_mass
    )
