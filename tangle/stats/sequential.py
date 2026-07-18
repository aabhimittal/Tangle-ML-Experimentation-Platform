"""Always-valid sequential testing via the mixture SPRT (mSPRT).

Fixed-horizon p-values are only valid if you analyze exactly once at a
pre-committed sample size. Real experiment dashboards are watched daily,
which inflates false positives badly ("peeking"). The mSPRT fixes this:
its p-value process is valid at *every* look — you may stop the moment it
crosses alpha and the type-I error guarantee still holds.

We use the normal mixture form (Pekelis et al., "Always Valid Inference",
the approach behind Optimizely's stats engine). For a two-sample stream
with per-group size n, observed mean difference theta_hat, and per-unit
variance sigma^2 in each group (so Var(theta_hat) = 2*sigma^2/n), the
mixture likelihood ratio against H0: theta = 0 with a N(0, tau^2) prior
over effect sizes is:

    Lambda_n = sqrt(2*sigma^2 / (2*sigma^2 + n*tau^2))
               * exp( n^2 * tau^2 * theta_hat^2
                      / (4*sigma^2 * (2*sigma^2 + n*tau^2)) )

and the always-valid p-value is min over looks of 1/Lambda_n.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class SequentialResult:
    p_value: float
    likelihood_ratio: float

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


class MixtureSPRT:
    """Stateful always-valid p-value for a stream of two-sample looks.

    tau is the standard deviation of the mixture prior over effect sizes;
    a value near the smallest effect you care to detect gives the best
    power/speed trade-off. The p-value is monotonically non-increasing
    across looks, which is what makes stopping at any time safe.
    """

    def __init__(self, tau: float = 0.1):
        if tau <= 0:
            raise ValueError("tau must be > 0")
        self.tau = tau
        self._p = 1.0

    def update(self, theta_hat: float, sigma_sq: float, n: int) -> SequentialResult:
        """Feed the current cumulative estimate.

        theta_hat: current estimate of the mean difference (treatment - control)
        sigma_sq:  current pooled per-unit variance estimate
        n:         per-group sample size so far
        """
        if n <= 0 or sigma_sq <= 0:
            return SequentialResult(self._p, 1.0)
        tau_sq = self.tau * self.tau
        v = 2.0 * sigma_sq
        denom = v + n * tau_sq
        log_lr = 0.5 * math.log(v / denom) + (
            n * n * tau_sq * theta_hat * theta_hat
        ) / (2.0 * v * denom)
        lr = math.exp(min(log_lr, 700.0))  # cap to avoid overflow
        self._p = min(self._p, 1.0 / lr if lr > 0 else 1.0)
        return SequentialResult(self._p, lr)
