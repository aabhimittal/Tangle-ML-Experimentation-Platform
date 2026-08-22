"""Outlier handling for heavy-tailed metrics.

Revenue, session length, and item counts are heavy-tailed: a handful of
units carry a large share of the total. A t-test on such data is not
wrong so much as useless — the variance is dominated by whichever group
happened to draw the biggest whale, so the confidence interval is wide,
unstable, and flips sign between looks.

The standard industrial fix is winsorization: cap values at a high
percentile before testing. Two details decide whether it helps or
silently biases the result:

  1. **The cap must be computed on the pooled sample.** Capping each
     group at its own 99th percentile applies a *different* transform to
     each group, which biases the difference in means — exactly the thing
     the test is measuring. Pooling makes the transform identical for
     both groups, so it is a pre-processing step rather than part of the
     estimand.
  2. **It changes the estimand and must be reported.** Winsorized revenue
     is not revenue. `OutlierDiagnostics` exists so a report can say how
     concentrated the metric was and how much mass the cap moved.
"""

from __future__ import annotations

from dataclasses import dataclass


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (the numpy/`inclusive` convention).

    q is in [0, 100].
    """
    if not values:
        raise ValueError("percentile of an empty sample is undefined")
    if not (0.0 <= q <= 100.0):
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


@dataclass
class OutlierDiagnostics:
    """How concentrated a metric is, and what a cap would do to it."""

    units: int
    max_value: float
    top_unit_share: float  # share of the total held by the single largest unit
    top_percent_share: float  # share held by the top 1% of units
    cap: float | None  # winsorization threshold, if one was applied
    capped_units: int  # how many units the cap actually moved
    mass_removed: float  # share of the total the cap removed

    @property
    def heavy_tailed(self) -> bool:
        """A single unit holding >1% of the total, or the top 1% of units
        holding >25%, means fixed-horizon CIs on the raw metric will be
        driven by tail draws rather than by the treatment."""
        return self.top_unit_share > 0.01 or self.top_percent_share > 0.25


def diagnose(values: list[float], cap: float | None = None) -> OutlierDiagnostics:
    """Summarize the tail of a sample (and the effect of an optional cap)."""
    n = len(values)
    if n == 0:
        return OutlierDiagnostics(0, 0.0, 0.0, 0.0, cap, 0, 0.0)
    total = sum(values)
    ordered = sorted(values, reverse=True)
    top_count = max(1, n // 100)
    if total > 0:
        top_unit_share = ordered[0] / total
        top_percent_share = sum(ordered[:top_count]) / total
    else:
        top_unit_share = top_percent_share = 0.0

    capped_units = 0
    mass_removed = 0.0
    if cap is not None:
        excess = sum(v - cap for v in values if v > cap)
        capped_units = sum(1 for v in values if v > cap)
        mass_removed = excess / total if total > 0 else 0.0
    return OutlierDiagnostics(
        units=n,
        max_value=ordered[0],
        top_unit_share=top_unit_share,
        top_percent_share=top_percent_share,
        cap=cap,
        capped_units=capped_units,
        mass_removed=mass_removed,
    )


def winsorize(values: list[float], cap: float) -> list[float]:
    """Clip values at `cap` (upper tail only — metrics here are >= 0)."""
    return [min(v, cap) for v in values]


def winsorize_groups(
    control: list[float], treatment: list[float], upper_percentile: float = 99.0
) -> tuple[list[float], list[float], float]:
    """Winsorize two groups at a *pooled* percentile.

    Returns (control, treatment, cap). The pooled cap is what keeps the
    transform identical across groups and therefore keeps the difference
    in means unbiased; see the module docstring.
    """
    pooled = control + treatment
    if not pooled:
        raise ValueError("winsorize_groups needs at least one observation")
    cap = percentile(pooled, upper_percentile)
    return winsorize(control, cap), winsorize(treatment, cap), cap
