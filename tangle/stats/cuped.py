"""CUPED variance reduction (Deng et al., 2013).

If a pre-experiment covariate X correlates with the experiment metric Y
(e.g. last month's spend vs. this month's spend), replace Y with

    Y_adj = Y - theta * (X - mean(X))

where theta = cov(Y, X) / var(X), estimated on the pooled sample so the
adjustment is identical for both groups and cannot bias the difference in
means. Variance shrinks by a factor of (1 - rho^2); at rho = 0.7 that is
half the samples for the same power.
"""

from __future__ import annotations


def cuped_adjust(
    y_control: list[float],
    x_control: list[float],
    y_treatment: list[float],
    x_treatment: list[float],
) -> tuple[list[float], list[float]]:
    """Return CUPED-adjusted (control, treatment) metric values."""
    if len(y_control) != len(x_control) or len(y_treatment) != len(x_treatment):
        raise ValueError("covariate and metric lists must align per unit")
    ys = y_control + y_treatment
    xs = x_control + x_treatment
    n = len(xs)
    if n < 3:
        return list(y_control), list(y_treatment)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x == 0:
        return list(y_control), list(y_treatment)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    theta = cov / var_x
    adj_c = [y - theta * (x - mean_x) for y, x in zip(y_control, x_control)]
    adj_t = [y - theta * (x - mean_x) for y, x in zip(y_treatment, x_treatment)]
    return adj_c, adj_t
