"""Experiment analysis: raw events in, decision-ready report out.

Pipeline per metric, treatment variant vs. control:
    1. SRM guardrail on exposure counts — a mismatch flags every result.
    2. Build per-unit values: exposed units with no metric events count as
       zero (dropping them is the classic way to bias toward whichever
       variant drives more engagement).
    3. Optional CUPED adjustment from a pre-experiment covariate metric.
    4. Fixed-horizon test (Welch t / two-proportion z) + mSPRT always-valid
       p-value, so the report is honest whether it's read once or daily.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tangle.core.models import Experiment, MetricKind, MetricSpec
from tangle.stats.cuped import cuped_adjust
from tangle.stats.frequentist import (
    SRMResult,
    TestResult,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)
from tangle.stats.sequential import MixtureSPRT
from tangle.storage.db import Store


@dataclass
class MetricComparison:
    metric: str
    variant: str
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    fixed_horizon: TestResult
    sequential_p: float
    cuped_applied: bool

    @property
    def significant_sequential(self) -> bool:
        return self.sequential_p < 0.05


@dataclass
class ExperimentReport:
    experiment_id: str
    experiment_name: str
    status: str
    exposures: dict[str, int]
    srm: SRMResult
    comparisons: list[MetricComparison] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        return not self.srm.mismatch


class ExperimentAnalyzer:
    def __init__(self, store: Store, tau: float = 0.1):
        self.store = store
        self.tau = tau

    def analyze(self, experiment_id: str) -> ExperimentReport:
        exp = self.store.get_experiment(experiment_id)
        exposures = self.store.exposure_counts(exp.id)
        srm = srm_check(exposures, exp.variant_weights())
        report = ExperimentReport(
            experiment_id=exp.id,
            experiment_name=exp.name,
            status=exp.status.value,
            exposures=exposures,
            srm=srm,
        )
        units = self.store.exposed_units(exp.id)
        control_key = exp.control_key
        control_units = units.get(control_key, [])
        if len(control_units) < 2:
            return report

        for spec in exp.metrics:
            for variant in exp.variants:
                if variant.key == control_key:
                    continue
                treatment_units = units.get(variant.key, [])
                if len(treatment_units) < 2:
                    continue
                comparison = self._compare(
                    exp, spec, variant.key, control_units, treatment_units
                )
                if comparison is not None:
                    report.comparisons.append(comparison)
        return report

    def _unit_values(
        self,
        metric: str,
        unit_ids: list[str],
        kind: MetricKind,
        since: float | None,
    ) -> list[float]:
        totals = self.store.unit_metric_totals(metric, unit_ids, since=since)
        if kind is MetricKind.CONVERSION:
            return [1.0 if totals.get(u, 0.0) > 0 else 0.0 for u in unit_ids]
        return [totals.get(u, 0.0) for u in unit_ids]

    def _compare(
        self,
        exp: Experiment,
        spec: MetricSpec,
        variant_key: str,
        control_units: list[str],
        treatment_units: list[str],
    ) -> MetricComparison | None:
        since = exp.started_at
        y_c = self._unit_values(spec.name, control_units, spec.kind, since)
        y_t = self._unit_values(spec.name, treatment_units, spec.kind, since)

        cuped_applied = False
        if spec.kind is MetricKind.CONTINUOUS and spec.cuped_covariate:
            # Covariate is pre-experiment data: no time restriction, and by
            # construction unaffected by treatment.
            x_c = self._unit_values(
                spec.cuped_covariate, control_units, MetricKind.CONTINUOUS, None
            )
            x_t = self._unit_values(
                spec.cuped_covariate, treatment_units, MetricKind.CONTINUOUS, None
            )
            if any(x_c) or any(x_t):
                y_c, y_t = cuped_adjust(y_c, x_c, y_t, x_t)
                cuped_applied = True

        mean_c = sum(y_c) / len(y_c)
        mean_t = sum(y_t) / len(y_t)

        if spec.kind is MetricKind.CONVERSION:
            fixed = two_proportion_ztest(
                int(sum(y_c)), len(y_c), int(sum(y_t)), len(y_t)
            )
            pooled = sum(y_c + y_t) / (len(y_c) + len(y_t))
            sigma_sq = pooled * (1 - pooled)
        else:
            try:
                fixed = welch_ttest(y_c, y_t)
            except ValueError:
                return None
            n_all = len(y_c) + len(y_t)
            mean_all = sum(y_c + y_t) / n_all
            sigma_sq = sum((v - mean_all) ** 2 for v in y_c + y_t) / max(
                1, n_all - 1
            )

        sprt = MixtureSPRT(tau=self.tau)
        n = min(len(y_c), len(y_t))
        seq = sprt.update(mean_t - mean_c, sigma_sq, n)

        lift = (mean_t - mean_c) / mean_c if mean_c != 0 else None
        return MetricComparison(
            metric=spec.name,
            variant=variant_key,
            control_mean=mean_c,
            treatment_mean=mean_t,
            relative_lift=lift,
            fixed_horizon=fixed,
            sequential_p=seq.p_value,
            cuped_applied=cuped_applied,
        )
