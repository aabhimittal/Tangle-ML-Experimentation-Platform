"""Experiment analysis: raw events in, decision-ready report out.

Pipeline per metric, treatment variant vs. control:

    1. SRM guardrail on exposure counts — a mismatch flags every result.
    2. Build per-unit values on the analyzed population (excluded units
       are already gone), bounded by the experiment's start and stop:
       exposed units with no metric events count as zero, since dropping
       them biases toward whichever variant drives more engagement.
    3. Optional winsorization at a pooled percentile for heavy-tailed
       metrics, then optional CUPED adjustment from a pre-experiment
       covariate. That order matters: cap the whales, then use the
       covariate to explain what is left.
    4. The test that fits the metric — Welch's t, a two-proportion z, or
       delta-method inference for ratio metrics whose analysis unit is
       not the randomization unit.
    5. An mSPRT always-valid p-value, so the report is honest whether it
       is read once or every morning.
    6. The achieved MDE, so a null result comes with the bound that makes
       it readable, and posterior decision metrics, so "should we ship"
       has an answer denominated in risk rather than in significance.

Then across the report as a whole:

    - Guardrail metrics are tested for non-inferiority against their
      declared margin instead of for a difference, and an underpowered
      guardrail blocks rather than passing.
    - Success metrics get a Benjamini-Hochberg correction as a family,
      because a report with many metrics and many variants manufactures
      winners otherwise.
    - Optional segment analysis, including a Simpson's-paradox check:
      every segment moving one way while the pooled number moves the
      other is a real and badly counterintuitive pattern.
    - A single decision with its reasons attached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from tangle.core.models import Experiment, MetricKind, MetricSpec
from tangle.stats.bayesian import BayesianResult, beta_binomial_decision, normal_decision
from tangle.stats.cuped import cuped_adjust
from tangle.stats.frequentist import (
    SRMResult,
    TestResult,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)
from tangle.stats.guardrails import (
    GuardrailResult,
    GuardrailVerdict,
    non_inferiority_test,
    relative_margin_to_absolute,
)
from tangle.stats.multiple import CorrectionSummary, correct
from tangle.stats.power import mde as compute_mde
from tangle.stats.ratio import ratio_estimate, ratio_test
from tangle.stats.robust import OutlierDiagnostics, diagnose, winsorize_groups
from tangle.stats.sequential import MixtureSPRT
from tangle.storage.db import Store

_Z_975 = 1.959963984540054

# Below this many units a segment is noise, not a finding.
MIN_SEGMENT_UNITS = 30

# Relative effect a metric is considered "resolved" against when the spec
# does not declare its own. A flat result is only evidence of no effect
# once the experiment could have detected a change of at least this size;
# five percent is a common default for a practical significance
# threshold, and any team that cares should set it per metric.
DEFAULT_TARGET_MDE = 0.05


class DecisionVerdict(str, Enum):
    SHIP = "ship"
    DO_NOT_SHIP = "do_not_ship"
    KEEP_RUNNING = "keep_running"
    UNTRUSTWORTHY = "untrustworthy"


@dataclass
class MetricComparison:
    metric: str
    variant: str
    kind: MetricKind
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    fixed_horizon: TestResult
    sequential_p: float
    n_control: int
    n_treatment: int
    cuped_applied: bool = False
    winsorize_cap: float | None = None
    outliers: OutlierDiagnostics | None = None
    bayes: BayesianResult | None = None
    # Smallest effect this comparison could have detected, absolute and
    # as a fraction of the control mean.
    mde_absolute: float = 0.0
    mde_relative: float | None = None
    # Family-wise adjusted p-value, filled in once the whole report is
    # assembled and the size of the family is known.
    adjusted_p: float | None = None
    # Practical significance threshold this metric is judged against.
    target_mde: float = DEFAULT_TARGET_MDE

    @property
    def standard_error(self) -> float:
        return (self.fixed_horizon.ci_high - self.fixed_horizon.ci_low) / (2 * _Z_975)

    @property
    def significant_sequential(self) -> bool:
        return self.sequential_p < 0.05

    @property
    def significant(self) -> bool:
        """Significance after multiple-comparison correction.

        Falls back to the raw p-value only when no correction has been
        applied (a single-comparison report).
        """
        p = self.adjusted_p if self.adjusted_p is not None else self.fixed_horizon.p_value
        return p < 0.05

    @property
    def conclusive(self) -> bool:
        """Did the experiment resolve this metric either way?

        A win is always conclusive. A flat result is conclusive only if
        the experiment had the resolution to detect an effect the team
        would have cared about — otherwise "we saw nothing" is a
        statement about the sample size, not about the treatment.
        """
        if self.significant:
            return True
        if self.mde_relative is None:
            # No baseline to express a relative threshold against; fall
            # back to whether the observed effect clears the MDE.
            return abs(self.fixed_horizon.estimate) >= self.mde_absolute
        return self.mde_relative <= self.target_mde


@dataclass
class SegmentResult:
    """One segment's slice of a comparison."""

    value: str
    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    p_value: float


@dataclass
class SegmentAnalysis:
    """A comparison broken out by one attribute."""

    attribute: str
    metric: str
    variant: str
    overall_lift: float | None
    segments: list[SegmentResult] = field(default_factory=list)
    simpsons_paradox: bool = False

    @property
    def heterogeneous(self) -> bool:
        """Do segments disagree about the direction of the effect?"""
        directions = {
            s.relative_lift > 0
            for s in self.segments
            if s.relative_lift not in (None, 0.0)
        }
        return len(directions) > 1


@dataclass
class Decision:
    verdict: DecisionVerdict
    reasons: list[str] = field(default_factory=list)

    @property
    def shippable(self) -> bool:
        return self.verdict is DecisionVerdict.SHIP


@dataclass
class ExperimentReport:
    experiment_id: str
    experiment_name: str
    status: str
    exposures: dict[str, int]
    srm: SRMResult
    comparisons: list[MetricComparison] = field(default_factory=list)
    guardrails: list[GuardrailResult] = field(default_factory=list)
    segments: list[SegmentAnalysis] = field(default_factory=list)
    correction: CorrectionSummary | None = None
    decision: Decision | None = None
    excluded_units: int = 0

    @property
    def trustworthy(self) -> bool:
        return not self.srm.mismatch


class ExperimentAnalyzer:
    def __init__(
        self,
        store: Store,
        tau: float = 0.1,
        alpha: float = 0.05,
        correction_method: str = "bh",
    ):
        self.store = store
        self.tau = tau
        self.alpha = alpha
        self.correction_method = correction_method

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def analyze(
        self, experiment_id: str, segment_by: list[str] | None = None
    ) -> ExperimentReport:
        exp = self.store.get_experiment(experiment_id)
        exposures = self.store.exposure_counts(exp.id)
        all_exposures = self.store.exposure_counts(exp.id, include_excluded=True)
        srm = srm_check(exposures, exp.variant_weights())
        report = ExperimentReport(
            experiment_id=exp.id,
            experiment_name=exp.name,
            status=exp.status.value,
            exposures=exposures,
            srm=srm,
            excluded_units=sum(all_exposures.values()) - sum(exposures.values()),
        )
        units = self.store.exposed_units(exp.id)
        control_key = exp.control_key
        control_units = units.get(control_key, [])
        if len(control_units) < 2:
            report.decision = self._decide(report, exp)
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
                if comparison is None:
                    continue
                if spec.is_guardrail:
                    report.guardrails.append(self._guardrail(spec, comparison))
                else:
                    report.comparisons.append(comparison)

        self._apply_correction(report)

        for attribute in segment_by or []:
            report.segments.extend(
                self._segment(exp, attribute, control_key, units, report)
            )

        report.decision = self._decide(report, exp)
        return report

    # ------------------------------------------------------------------
    # Per-metric comparison
    # ------------------------------------------------------------------

    def _unit_values(
        self,
        metric: str,
        unit_ids: list[str],
        kind: MetricKind,
        since: float | None,
        until: float | None = None,
    ) -> list[float]:
        totals = self.store.unit_metric_totals(
            metric, unit_ids, since=since, until=until
        )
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
        since, until = exp.started_at, exp.analysis_end
        if spec.kind is MetricKind.RATIO:
            return self._compare_ratio(
                exp, spec, variant_key, control_units, treatment_units, since, until
            )

        y_c = self._unit_values(spec.name, control_units, spec.kind, since, until)
        y_t = self._unit_values(spec.name, treatment_units, spec.kind, since, until)

        outliers = None
        cap = None
        if spec.kind is MetricKind.CONTINUOUS:
            outliers = diagnose(y_c + y_t)
            if spec.winsorize_percentile is not None:
                y_c, y_t, cap = winsorize_groups(
                    y_c, y_t, spec.winsorize_percentile
                )
                outliers = diagnose(
                    self._unit_values(
                        spec.name, control_units + treatment_units, spec.kind,
                        since, until,
                    ),
                    cap=cap,
                )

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
            successes_c, successes_t = int(sum(y_c)), int(sum(y_t))
            fixed = two_proportion_ztest(
                successes_c, len(y_c), successes_t, len(y_t)
            )
            pooled = sum(y_c + y_t) / (len(y_c) + len(y_t))
            variance = pooled * (1 - pooled)
            bayes: BayesianResult | None = beta_binomial_decision(
                successes_c, len(y_c), successes_t, len(y_t)
            )
        else:
            try:
                fixed = welch_ttest(y_c, y_t)
            except ValueError:
                return None
            n_all = len(y_c) + len(y_t)
            mean_all = sum(y_c + y_t) / n_all
            variance = sum((v - mean_all) ** 2 for v in y_c + y_t) / max(1, n_all - 1)
            bayes = normal_decision(
                mean_c,
                _sample_variance(y_c),
                len(y_c),
                mean_t,
                _sample_variance(y_t),
                len(y_t),
            )

        return self._finish(
            spec,
            variant_key,
            mean_c,
            mean_t,
            fixed,
            variance,
            len(y_c),
            len(y_t),
            cuped_applied=cuped_applied,
            winsorize_cap=cap,
            outliers=outliers,
            bayes=bayes,
        )

    def _compare_ratio(
        self,
        exp: Experiment,
        spec: MetricSpec,
        variant_key: str,
        control_units: list[str],
        treatment_units: list[str],
        since: float | None,
        until: float | None,
    ) -> MetricComparison | None:
        """Ratio metric: the randomization unit is still the user, but the
        metric divides two per-unit sums, so the variance has to come
        from the delta method rather than from treating events as
        independent."""
        assert spec.denominator is not None  # guaranteed at creation time
        numerators_c = self._unit_values(
            spec.name, control_units, MetricKind.CONTINUOUS, since, until
        )
        numerators_t = self._unit_values(
            spec.name, treatment_units, MetricKind.CONTINUOUS, since, until
        )
        denominators_c = self._unit_values(
            spec.denominator, control_units, MetricKind.CONTINUOUS, since, until
        )
        denominators_t = self._unit_values(
            spec.denominator, treatment_units, MetricKind.CONTINUOUS, since, until
        )
        try:
            est_c = ratio_estimate(numerators_c, denominators_c)
            est_t = ratio_estimate(numerators_t, denominators_t)
            fixed = ratio_test(
                numerators_c, denominators_c, numerators_t, denominators_t
            )
        except ValueError:
            # No denominator mass anywhere yet: nothing to report.
            return None

        n = min(len(control_units), len(treatment_units))
        # Re-express the delta-method variance of the difference as an
        # equivalent per-unit variance, so the sequential test, the MDE,
        # and the posterior all consume the same shape as other metrics.
        variance = (est_c.variance + est_t.variance) * n / 2.0
        bayes = normal_decision(
            est_c.ratio, est_c.variance * len(control_units), len(control_units),
            est_t.ratio, est_t.variance * len(treatment_units), len(treatment_units),
        )
        return self._finish(
            spec,
            variant_key,
            est_c.ratio,
            est_t.ratio,
            fixed,
            variance,
            len(control_units),
            len(treatment_units),
            bayes=bayes,
        )

    def _finish(
        self,
        spec: MetricSpec,
        variant_key: str,
        mean_c: float,
        mean_t: float,
        fixed: TestResult,
        variance: float,
        n_c: int,
        n_t: int,
        cuped_applied: bool = False,
        winsorize_cap: float | None = None,
        outliers: OutlierDiagnostics | None = None,
        bayes: BayesianResult | None = None,
    ) -> MetricComparison:
        sprt = MixtureSPRT(tau=self.tau)
        sequential = sprt.update(mean_t - mean_c, variance, min(n_c, n_t))
        detectable = compute_mde(variance, n_c, n_t, alpha=self.alpha)
        return MetricComparison(
            metric=spec.name,
            variant=variant_key,
            kind=spec.kind,
            control_mean=mean_c,
            treatment_mean=mean_t,
            relative_lift=(mean_t - mean_c) / mean_c if mean_c != 0 else None,
            fixed_horizon=fixed,
            sequential_p=sequential.p_value,
            n_control=n_c,
            n_treatment=n_t,
            cuped_applied=cuped_applied,
            winsorize_cap=winsorize_cap,
            outliers=outliers,
            bayes=bayes,
            mde_absolute=detectable,
            mde_relative=detectable / abs(mean_c) if mean_c != 0 else None,
            target_mde=(
                spec.minimum_detectable_effect
                if spec.minimum_detectable_effect is not None
                else DEFAULT_TARGET_MDE
            ),
        )

    # ------------------------------------------------------------------
    # Report-level passes
    # ------------------------------------------------------------------

    def _apply_correction(self, report: ExperimentReport) -> None:
        """Correct the success metrics as one family.

        Guardrails are deliberately excluded: they are not competing
        hypotheses about a win, and making them harder to trip is the
        opposite of what they are for.
        """
        if len(report.comparisons) < 2:
            return
        adjusted, summary = correct(
            [c.fixed_horizon.p_value for c in report.comparisons],
            method=self.correction_method,
            alpha=self.alpha,
        )
        for comparison, value in zip(report.comparisons, adjusted):
            comparison.adjusted_p = value
        report.correction = summary

    def _guardrail(
        self, spec: MetricSpec, comparison: MetricComparison
    ) -> GuardrailResult:
        margin = relative_margin_to_absolute(
            comparison.control_mean, spec.guardrail_margin
        )
        variance = comparison.standard_error**2 * (
            comparison.n_control * comparison.n_treatment
        ) / (comparison.n_control + comparison.n_treatment)
        return non_inferiority_test(
            metric=spec.name,
            estimate=comparison.fixed_horizon.estimate,
            standard_error=comparison.standard_error,
            margin=margin,
            higher_is_better=spec.higher_is_better,
            alpha=self.alpha,
            variance=variance if variance > 0 else None,
        )

    def _segment(
        self,
        exp: Experiment,
        attribute: str,
        control_key: str,
        units: dict[str, list[str]],
        report: ExperimentReport,
    ) -> list[SegmentAnalysis]:
        """Break each success metric out by one stored attribute."""
        analyses: list[SegmentAnalysis] = []
        all_units = [u for group in units.values() for u in group]
        values = self.store.attribute_values(all_units, attribute)
        if not values:
            return analyses

        specs = {m.name: m for m in exp.metrics if not m.is_guardrail}
        for comparison in report.comparisons:
            spec = specs.get(comparison.metric)
            if spec is None:
                continue
            analysis = SegmentAnalysis(
                attribute=attribute,
                metric=comparison.metric,
                variant=comparison.variant,
                overall_lift=comparison.relative_lift,
            )
            control_units = units.get(control_key, [])
            treatment_units = units.get(comparison.variant, [])
            # `values` already covers only exposed units, so its value set
            # is exactly the set of segments present.
            for segment_value in sorted({str(v) for v in values.values()}):
                segment_c = [
                    u for u in control_units if str(values.get(u)) == segment_value
                ]
                segment_t = [
                    u for u in treatment_units if str(values.get(u)) == segment_value
                ]
                if (
                    len(segment_c) < MIN_SEGMENT_UNITS
                    or len(segment_t) < MIN_SEGMENT_UNITS
                ):
                    continue
                sub = self._compare(exp, spec, comparison.variant, segment_c, segment_t)
                if sub is None:
                    continue
                analysis.segments.append(
                    SegmentResult(
                        value=segment_value,
                        n_control=sub.n_control,
                        n_treatment=sub.n_treatment,
                        control_mean=sub.control_mean,
                        treatment_mean=sub.treatment_mean,
                        relative_lift=sub.relative_lift,
                        p_value=sub.fixed_horizon.p_value,
                    )
                )
            analysis.simpsons_paradox = _detect_simpsons(analysis)
            if analysis.segments:
                analyses.append(analysis)
        return analyses

    def _decide(self, report: ExperimentReport, exp: Experiment) -> Decision:
        """Turn the report into one recommendation with its reasons.

        The ordering is deliberate. Trust first: a broken assignment
        invalidates everything downstream, so nothing else is worth
        reading. Then guardrails, which can only ever block. Only then
        the success metrics.
        """
        reasons: list[str] = []
        if report.srm.mismatch:
            return Decision(
                DecisionVerdict.UNTRUSTWORTHY,
                [
                    f"sample ratio mismatch (p={report.srm.p_value:.2g}): the "
                    "observed split does not match the configured one, so no "
                    "metric from this experiment can be trusted"
                ],
            )
        if not report.exposures:
            return Decision(DecisionVerdict.KEEP_RUNNING, ["no exposures yet"])

        blocking = [g for g in report.guardrails if g.blocks_launch]
        for guardrail in blocking:
            if guardrail.verdict is GuardrailVerdict.FAIL:
                reasons.append(
                    f"guardrail '{guardrail.metric}' breached: harm "
                    f"{guardrail.harm:.4g} exceeds the {guardrail.margin:.4g} margin"
                )
            else:
                extra = (
                    f"; ~{guardrail.required_units_per_group} units per group "
                    "would resolve it"
                    if guardrail.required_units_per_group
                    else ""
                )
                reasons.append(
                    f"guardrail '{guardrail.metric}' unresolved: the data cannot "
                    f"rule out harm beyond the {guardrail.margin:.4g} margin{extra}"
                )
        if blocking:
            return Decision(DecisionVerdict.DO_NOT_SHIP, reasons)

        primary = next(
            (c for c in report.comparisons if not _is_guardrail(exp, c.metric)), None
        )
        if primary is None:
            return Decision(
                DecisionVerdict.KEEP_RUNNING, ["no success metric has data yet"]
            )

        label = f"{primary.metric} on '{primary.variant}'"
        if primary.significant:
            direction = "improved" if primary.fixed_horizon.estimate > 0 else "regressed"
            lift = (
                f" ({primary.relative_lift:+.2%})"
                if primary.relative_lift is not None
                else ""
            )
            reasons.append(f"{label} {direction}{lift}")
            if report.correction and report.correction.suppressed:
                reasons.append(
                    f"{report.correction.suppressed} other comparison(s) did not "
                    f"survive {report.correction.method} correction"
                )
            verdict = (
                DecisionVerdict.SHIP
                if primary.fixed_horizon.estimate > 0
                else DecisionVerdict.DO_NOT_SHIP
            )
            return Decision(verdict, reasons)

        if not primary.conclusive:
            bound = (
                f" (could only detect {primary.mde_relative:.2%}, "
                f"target {primary.target_mde:.2%})"
                if primary.mde_relative is not None
                else ""
            )
            reasons.append(f"{label} is not resolved yet{bound}")
            return Decision(DecisionVerdict.KEEP_RUNNING, reasons)

        reasons.append(
            f"{label} is flat, and the experiment could have detected a "
            f"{primary.mde_relative:.2%} change"
            if primary.mde_relative is not None
            else f"{label} is flat"
        )
        return Decision(DecisionVerdict.DO_NOT_SHIP, reasons)


def _sample_variance(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((v - mean) ** 2 for v in values) / (n - 1)


def _is_guardrail(exp: Experiment, metric: str) -> bool:
    return any(m.name == metric and m.is_guardrail for m in exp.metrics)


def _detect_simpsons(analysis: SegmentAnalysis) -> bool:
    """Every segment moving one way while the pooled number moves the other.

    Not a paradox in any real sense — it happens whenever the segments
    have both different baselines and a different treatment/control mix,
    which a mid-experiment ramp or a targeted rollout produces easily.
    It is worth flagging loudly because the pooled number is the one
    people read, and in this situation it is the misleading one.
    """
    lifts = [
        s.relative_lift
        for s in analysis.segments
        if s.relative_lift is not None and s.relative_lift != 0.0
    ]
    if len(lifts) < 2 or analysis.overall_lift in (None, 0.0):
        return False
    all_positive = all(lift > 0 for lift in lifts)
    all_negative = all(lift < 0 for lift in lifts)
    if not (all_positive or all_negative):
        return False
    return (all_positive and analysis.overall_lift < 0) or (
        all_negative and analysis.overall_lift > 0
    )
