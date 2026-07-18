"""Fixed-horizon tests and data-quality guardrails.

- Welch's t-test for continuous metrics (no equal-variance assumption).
- Two-proportion z-test for conversion metrics.
- Sample-ratio-mismatch (SRM) chi-square check: if the observed traffic
  split diverges from the configured split, something upstream is broken
  (bot filtering, redirect bugs, logging loss) and *no* result from the
  experiment should be trusted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tangle.stats.distributions import chi2_sf, normal_sf, t_sf


@dataclass
class TestResult:
    estimate: float  # difference: treatment - control
    ci_low: float
    ci_high: float
    p_value: float
    statistic: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def _mean_var(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var


def welch_ttest(control: list[float], treatment: list[float]) -> TestResult:
    """Welch's unequal-variance t-test with Welch-Satterthwaite df."""
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("welch_ttest needs at least 2 samples per group")
    m_c, v_c = _mean_var(control)
    m_t, v_t = _mean_var(treatment)
    n_c, n_t = len(control), len(treatment)
    diff = m_t - m_c
    se_sq = v_c / n_c + v_t / n_t
    if se_sq == 0:
        p = 1.0 if diff == 0 else 0.0
        return TestResult(diff, diff, diff, p, 0.0 if diff == 0 else math.inf)
    se = math.sqrt(se_sq)
    t = diff / se
    df = se_sq**2 / (
        (v_c / n_c) ** 2 / (n_c - 1) + (v_t / n_t) ** 2 / (n_t - 1)
    )
    p = 2.0 * t_sf(abs(t), df)
    # Normal-quantile CI is accurate at experiment-scale sample sizes.
    half = 1.959963984540054 * se
    return TestResult(diff, diff - half, diff + half, min(p, 1.0), t)


def two_proportion_ztest(
    successes_c: int, n_c: int, successes_t: int, n_t: int
) -> TestResult:
    """Two-proportion z-test with pooled SE for the test statistic and
    unpooled SE for the confidence interval (standard practice)."""
    if n_c == 0 or n_t == 0:
        raise ValueError("two_proportion_ztest needs non-empty groups")
    p_c = successes_c / n_c
    p_t = successes_t / n_t
    diff = p_t - p_c
    pooled = (successes_c + successes_t) / (n_c + n_t)
    se_pooled_sq = pooled * (1 - pooled) * (1 / n_c + 1 / n_t)
    if se_pooled_sq == 0:
        return TestResult(diff, diff, diff, 1.0, 0.0)
    z = diff / math.sqrt(se_pooled_sq)
    p = 2.0 * normal_sf(abs(z))
    se_unpooled = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    half = 1.959963984540054 * se_unpooled
    return TestResult(diff, diff - half, diff + half, min(p, 1.0), z)


@dataclass
class SRMResult:
    p_value: float
    observed: dict[str, int]
    expected: dict[str, float]

    @property
    def mismatch(self) -> bool:
        # Conventional strict threshold: SRM checks run on huge samples and
        # a real mismatch produces astronomically small p-values.
        return self.p_value < 0.001


def srm_check(observed: dict[str, int], weights: dict[str, float]) -> SRMResult:
    """Chi-square goodness-of-fit of observed exposure counts vs. the
    configured variant weights."""
    total = sum(observed.values())
    expected = {k: weights[k] * total for k in weights}
    if total == 0:
        return SRMResult(1.0, observed, expected)
    stat = sum(
        (observed.get(k, 0) - e) ** 2 / e for k, e in expected.items() if e > 0
    )
    df = max(1, len(weights) - 1)
    return SRMResult(chi2_sf(stat, df), observed, expected)
