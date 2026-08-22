"""Multiple-comparison correction.

A report with 20 metrics against 3 variants runs 60 hypothesis tests. At
alpha = 0.05 roughly three of them come back "significant" on a pure A/A
test. Teams then ship on the winner. This is the most common way a
statistically careful platform still produces false launches, and it is
entirely mechanical to fix.

Two procedures, for two different questions:

  - **Holm-Bonferroni** controls the family-wise error rate: the
    probability of *any* false positive in the family. Strict; the right
    choice for guardrails, where a single missed regression is what you
    are afraid of.
  - **Benjamini-Hochberg** controls the false discovery rate: the
    expected *share* of the declared winners that are false. Much more
    powerful with many metrics, and the right choice for exploratory
    secondary metrics.

Both return adjusted p-values in the caller's original order, so a
comparison can carry its own corrected number rather than the caller
having to track an index. Both are also enforced monotone, which is easy
to get wrong: the raw step-up/step-down recursions can otherwise produce
an adjusted p-value that is smaller for a larger raw p-value.
"""

from __future__ import annotations

from dataclasses import dataclass


def _validate(p_values: list[float]) -> None:
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-values must be in [0, 1], got {p}")


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """BH-adjusted p-values (q-values), in the input's order.

    q_(i) = min over j >= i of ( m / j * p_(j) ), clipped to 1.
    """
    _validate(p_values)
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 1.0
    # Walk from the largest p-value down, keeping the running minimum:
    # this is what makes the result monotone in the raw p-value.
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        running = min(running, p_values[idx] * m / rank)
        adjusted[idx] = min(1.0, running)
    return adjusted


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input's order.

    p_(i)' = max over j <= i of ( (m - j + 1) * p_(j) ), clipped to 1.
    """
    _validate(p_values)
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank in range(1, m + 1):
        idx = order[rank - 1]
        running = max(running, p_values[idx] * (m - rank + 1))
        adjusted[idx] = min(1.0, running)
    return adjusted


@dataclass
class CorrectionSummary:
    """What a correction did to a family of tests."""

    method: str
    alpha: float
    tests: int
    raw_significant: int
    adjusted_significant: int

    @property
    def suppressed(self) -> int:
        """Results that looked significant before correction and did not
        survive it — the false launches that were avoided."""
        return self.raw_significant - self.adjusted_significant


def correct(
    p_values: list[float], method: str = "bh", alpha: float = 0.05
) -> tuple[list[float], CorrectionSummary]:
    """Apply a correction and summarize its effect."""
    if method == "bh":
        adjusted = benjamini_hochberg(p_values)
    elif method == "holm":
        adjusted = holm_bonferroni(p_values)
    elif method == "none":
        adjusted = list(p_values)
    else:
        raise ValueError(f"unknown correction method '{method}'")
    summary = CorrectionSummary(
        method=method,
        alpha=alpha,
        tests=len(p_values),
        raw_significant=sum(1 for p in p_values if p < alpha),
        adjusted_significant=sum(1 for p in adjusted if p < alpha),
    )
    return adjusted, summary
