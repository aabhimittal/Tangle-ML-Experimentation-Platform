"""Power, sample size, and minimum detectable effect.

Two questions this answers, one before the experiment and one after:

  - *Before*: how many units do we need to detect the effect we care
    about? Running an experiment that cannot possibly reach significance
    is the cheapest mistake to avoid and the most common one made.
  - *After*: a null result is ambiguous. "Treatment did not beat control"
    and "we could not have detected a 10% lift if it existed" are very
    different sentences, and only the second is usually true. Reporting
    the *achieved* MDE next to every non-significant result turns a
    meaningless null into an actionable bound.

All formulas use the normal approximation, which is what experiment
planning uses in practice — at experiment-scale n the t-correction is
smaller than the uncertainty in the baseline estimate itself.

For a two-sided test at level alpha with power (1 - beta), an absolute
effect delta, per-unit variance sigma^2, and allocation ratio
k = n_treatment / n_control:

    n_control = (z_{1-alpha/2} + z_{1-beta})^2 * sigma^2 * (1 + 1/k) / delta^2
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tangle.stats.distributions import normal_cdf, normal_ppf


@dataclass
class PowerResult:
    """A sample-size plan for one metric."""

    n_control: int
    n_treatment: int
    absolute_effect: float
    baseline: float
    alpha: float
    power: float

    @property
    def total(self) -> int:
        return self.n_control + self.n_treatment

    @property
    def relative_effect(self) -> float | None:
        if self.baseline == 0:
            return None
        return self.absolute_effect / self.baseline


def _z_pair(alpha: float, power: float) -> tuple[float, float]:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0, 1)")
    return normal_ppf(1.0 - alpha / 2.0), normal_ppf(power)


def sample_size(
    variance: float,
    absolute_effect: float,
    alpha: float = 0.05,
    power: float = 0.8,
    allocation_ratio: float = 1.0,
    baseline: float = 0.0,
) -> PowerResult:
    """Units per group needed to detect `absolute_effect`."""
    if variance < 0:
        raise ValueError("variance must be >= 0")
    if absolute_effect == 0:
        raise ValueError("cannot power a test for a zero effect")
    if allocation_ratio <= 0:
        raise ValueError("allocation_ratio must be > 0")
    z_alpha, z_beta = _z_pair(alpha, power)
    k = allocation_ratio
    n_c = (
        (z_alpha + z_beta) ** 2 * variance * (1.0 + 1.0 / k) / absolute_effect**2
    )
    n_control = max(1, math.ceil(n_c))
    return PowerResult(
        n_control=n_control,
        n_treatment=max(1, math.ceil(n_control * k)),
        absolute_effect=abs(absolute_effect),
        baseline=baseline,
        alpha=alpha,
        power=power,
    )


def sample_size_proportion(
    baseline_rate: float,
    relative_effect: float,
    alpha: float = 0.05,
    power: float = 0.8,
    allocation_ratio: float = 1.0,
) -> PowerResult:
    """Sample size for a conversion metric, sized on a relative lift.

    Uses the variance at the midpoint of the two rates, which is the
    standard planning convention and slightly conservative relative to
    the exact pooled-variance formula.
    """
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be in (0, 1)")
    if relative_effect == 0:
        raise ValueError("cannot power a test for a zero effect")
    treated_rate = baseline_rate * (1.0 + relative_effect)
    if not (0.0 < treated_rate < 1.0):
        raise ValueError(
            "baseline_rate * (1 + relative_effect) must stay inside (0, 1)"
        )
    absolute = treated_rate - baseline_rate
    midpoint = (baseline_rate + treated_rate) / 2.0
    return sample_size(
        variance=midpoint * (1.0 - midpoint),
        absolute_effect=absolute,
        alpha=alpha,
        power=power,
        allocation_ratio=allocation_ratio,
        baseline=baseline_rate,
    )


def mde(
    variance: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest absolute effect detectable at the given sample sizes.

    This is the number that makes a null result meaningful: "we saw
    +0.4% and could only have detected +3.1%" is a statement about the
    experiment's resolution, not about the treatment.
    """
    if n_control < 1 or n_treatment < 1:
        raise ValueError("sample sizes must be >= 1")
    if variance <= 0:
        return 0.0
    z_alpha, z_beta = _z_pair(alpha, power)
    se = math.sqrt(variance * (1.0 / n_control + 1.0 / n_treatment))
    return (z_alpha + z_beta) * se


def relative_mde(
    variance: float,
    baseline: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float | None:
    """`mde` expressed as a fraction of the control mean."""
    if baseline == 0:
        return None
    return mde(variance, n_control, n_treatment, alpha, power) / abs(baseline)


def achieved_power(
    absolute_effect: float, standard_error: float, alpha: float = 0.05
) -> float:
    """Power the experiment actually had against a given true effect.

    Post-hoc power computed at the *observed* effect is a well-known
    fallacy (it is a monotone restatement of the p-value). This function
    is for the legitimate use: plugging in the effect the team cared
    about in advance, to ask whether a null result was informative.
    """
    if standard_error <= 0:
        return 1.0 if absolute_effect != 0 else 0.0
    z_alpha = normal_ppf(1.0 - alpha / 2.0)
    lam = abs(absolute_effect) / standard_error
    # Two-sided power; the far-tail term is negligible but exact here.
    return normal_cdf(lam - z_alpha) + normal_cdf(-lam - z_alpha)
