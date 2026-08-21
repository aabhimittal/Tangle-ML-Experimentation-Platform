"""Guardrail metrics and non-inferiority testing.

Guardrails are the metrics an experiment must not break: latency, crash
rate, unsubscribes, support contacts. Almost every platform tests them
the same way it tests success metrics — two-sided, against a null of no
change — and reports "not significant" as a pass. That is backwards, and
it is how regressions ship.

"Not significant" means *the data could not distinguish the treatment
from control*. On a guardrail with a fraction of the traffic, or a noisy
metric like p95 latency, that is the expected outcome whether or not a
real regression exists. Absence of evidence gets recorded as evidence of
absence, and a 4% latency regression rides out under a green check.

The correct framing is non-inferiority against a pre-declared margin: how
much degradation the team is willing to tolerate. That turns the question
into "can we rule out a regression bigger than the margin?", which has
three honest answers, not two:

    PASS          the confidence bound on harm sits inside the margin —
                  we can rule out an intolerable regression
    FAIL          the confidence bound sits entirely beyond the margin —
                  the guardrail is breached
    INCONCLUSIVE  the bound straddles the margin — the experiment cannot
                  resolve the guardrail either way, and shipping on it is
                  a coin flip dressed as a green check

INCONCLUSIVE is the state every other framing silently reports as a pass.
`required_units_per_group` says how much more traffic would resolve it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from tangle.stats.distributions import normal_ppf, normal_sf


class GuardrailVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass
class GuardrailResult:
    """Outcome of a non-inferiority test on one guardrail metric."""

    metric: str
    verdict: GuardrailVerdict
    harm: float  # estimated degradation, positive = worse than control
    harm_low: float  # confidence bound, best plausible case
    harm_high: float  # confidence bound, worst plausible case
    margin: float  # tolerated degradation, absolute units
    p_value: float  # one-sided p for H0: harm >= margin
    alpha: float
    required_units_per_group: int | None  # to resolve an INCONCLUSIVE

    @property
    def blocks_launch(self) -> bool:
        """Anything that is not an established pass should stop a launch.

        Treating INCONCLUSIVE as blocking is the whole point: it is the
        state where the platform genuinely does not know.
        """
        return self.verdict is not GuardrailVerdict.PASS

    @property
    def breached(self) -> bool:
        return self.verdict is GuardrailVerdict.FAIL


def relative_margin_to_absolute(control_mean: float, relative_margin: float) -> float:
    """Turn "we tolerate a 1% regression" into absolute metric units."""
    if relative_margin < 0:
        raise ValueError("relative_margin must be >= 0")
    return abs(control_mean) * relative_margin


def non_inferiority_test(
    metric: str,
    estimate: float,
    standard_error: float,
    margin: float,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    variance: float | None = None,
) -> GuardrailResult:
    """Test whether a guardrail's degradation stays inside `margin`.

    `estimate` is the treatment-minus-control difference in the metric's
    own units. `margin` is the tolerated degradation as a positive
    number. `higher_is_better` orients the metric: conversion is
    higher-is-better, latency and crash rate are not.

    `variance` (per-unit, pooled) is optional and only used to size the
    traffic that would resolve an inconclusive verdict.
    """
    if margin < 0:
        raise ValueError("margin must be >= 0")
    if standard_error < 0:
        raise ValueError("standard_error must be >= 0")

    # Re-express everything on a "harm" axis so the logic below is
    # direction-agnostic: positive harm always means worse than control.
    harm = -estimate if higher_is_better else estimate

    z_alpha = normal_ppf(1.0 - alpha)
    half = z_alpha * standard_error
    harm_low, harm_high = harm - half, harm + half

    if standard_error > 0:
        p_value = normal_sf((margin - harm) / standard_error)
    else:
        p_value = 0.0 if harm >= margin else 1.0

    if harm_high < margin:
        verdict = GuardrailVerdict.PASS
    elif harm_low > margin:
        verdict = GuardrailVerdict.FAIL
    else:
        verdict = GuardrailVerdict.INCONCLUSIVE

    required = None
    if verdict is GuardrailVerdict.INCONCLUSIVE and variance and variance > 0:
        # Enough traffic for the one-sided bound to clear the margin,
        # assuming the observed harm is the truth.
        gap = margin - harm
        if gap > 0:
            per_group = 2.0 * variance * (z_alpha / gap) ** 2
            required = max(1, math.ceil(per_group))
    return GuardrailResult(
        metric=metric,
        verdict=verdict,
        harm=harm,
        harm_low=harm_low,
        harm_high=harm_high,
        margin=margin,
        p_value=min(1.0, max(0.0, p_value)),
        alpha=alpha,
        required_units_per_group=required,
    )
