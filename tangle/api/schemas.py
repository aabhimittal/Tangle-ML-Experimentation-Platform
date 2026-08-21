"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tangle.core.models import ExperimentStatus, MetricKind


class VariantIn(BaseModel):
    key: str
    weight: float = Field(gt=0)
    description: str = ""
    is_control: bool = False


class MetricSpecIn(BaseModel):
    name: str
    kind: MetricKind
    cuped_covariate: str | None = None
    # RATIO metrics only: the per-unit denominator metric.
    denominator: str | None = None
    winsorize_percentile: float | None = Field(default=None, gt=0, le=100)
    minimum_detectable_effect: float | None = Field(default=None, gt=0)
    is_guardrail: bool = False
    guardrail_margin: float = Field(default=0.0, ge=0)
    higher_is_better: bool = True


class ExperimentCreate(BaseModel):
    name: str
    hypothesis: str
    layer: str = "default"
    traffic: float = Field(default=1.0, gt=0, le=1)
    variants: list[VariantIn]
    metrics: list[MetricSpecIn]
    # Eligibility rule; see tangle.assignment.targeting.
    targeting: dict[str, Any] | None = None


class ExperimentOut(BaseModel):
    id: str
    name: str
    hypothesis: str
    layer: str
    status: ExperimentStatus
    traffic: float
    bucket_start: float
    bucket_end: float
    variants: list[VariantIn]
    metrics: list[MetricSpecIn]
    targeting: dict[str, Any] | None = None
    targeting_description: str = "everyone"
    created_at: float
    started_at: float | None
    stopped_at: float | None


class AssignmentRequest(BaseModel):
    unit_id: str
    # Targeting context. Also persisted, so the same values can segment
    # the results later.
    attributes: dict[str, Any] = {}


class AssignmentOut(BaseModel):
    experiment_id: str
    unit_id: str
    variant: str | None  # None => unit not in this experiment
    exposed: bool
    # False when a targeting rule filtered the unit out. An ineligible
    # unit is never logged as an exposure — it was not in the
    # experiment, and counting it would dilute both arms.
    eligible: bool = True


class RampRequest(BaseModel):
    traffic: float = Field(gt=0, le=1)
    actor: str = "api"


class ExcludeRequest(BaseModel):
    reason: str
    actor: str = "api"


class ExcludedUnitOut(BaseModel):
    unit_id: str
    reason: str


class AuditEntryOut(BaseModel):
    entity_type: str
    entity_id: str
    action: str
    detail: dict[str, Any]
    actor: str
    timestamp: float


class SampleSizeRequest(BaseModel):
    """Planning calculator input, before an experiment exists."""

    baseline_rate: float = Field(gt=0, lt=1)
    relative_effect: float
    alpha: float = Field(default=0.05, gt=0, lt=1)
    power: float = Field(default=0.8, gt=0, lt=1)
    allocation_ratio: float = Field(default=1.0, gt=0)


class SampleSizeOut(BaseModel):
    n_control: int
    n_treatment: int
    total: int
    absolute_effect: float
    relative_effect: float | None
    alpha: float
    power: float


class ArmStatsIn(BaseModel):
    successes: int = Field(ge=0)
    trials: int = Field(ge=0)


class AllocationRequest(BaseModel):
    arms: dict[str, ArmStatsIn]
    floor: float = Field(default=0.05, ge=0)
    draws: int = Field(default=2000, ge=1)
    seed: int | None = None


class AllocationOut(BaseModel):
    weights: dict[str, float]
    best_arm: str
    floor: float
    draws: int


class MetricEventIn(BaseModel):
    # allow_inf_nan=False: SQLite stores NaN as NULL and SUM() then skips
    # it, so a bad value would silently vanish instead of being caught.
    model_config = ConfigDict(allow_inf_nan=False)

    unit_id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    value: float = 1.0
    timestamp: float | None = None
    # Idempotency key: send one and a redelivered batch is absorbed
    # rather than double-counted.
    event_key: str | None = None


class MetricEventBatch(BaseModel):
    events: list[MetricEventIn]


class IngestOut(BaseModel):
    accepted: int
    duplicates: int
    submitted: int


class TestResultOut(BaseModel):
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool


class BayesOut(BaseModel):
    prob_treatment_better: float
    expected_loss_ship: float
    expected_loss_keep: float
    credible_low: float
    credible_high: float


class OutlierOut(BaseModel):
    max_value: float
    top_unit_share: float
    top_percent_share: float
    heavy_tailed: bool
    cap: float | None
    capped_units: int
    mass_removed: float


class ComparisonOut(BaseModel):
    metric: str
    variant: str
    kind: MetricKind
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    fixed_horizon: TestResultOut
    sequential_p: float
    significant_sequential: bool
    # Significance after multiple-comparison correction.
    significant: bool
    adjusted_p: float | None
    # Whether the experiment resolved this metric at all — a flat result
    # from an underpowered experiment is not evidence of no effect.
    conclusive: bool
    n_control: int
    n_treatment: int
    mde_absolute: float
    mde_relative: float | None
    target_mde: float
    cuped_applied: bool
    winsorize_cap: float | None
    outliers: OutlierOut | None = None
    bayes: BayesOut | None = None


class GuardrailOut(BaseModel):
    metric: str
    verdict: str  # pass | fail | inconclusive
    blocks_launch: bool
    harm: float
    harm_low: float
    harm_high: float
    margin: float
    p_value: float
    required_units_per_group: int | None


class SegmentResultOut(BaseModel):
    value: str
    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    p_value: float


class SegmentAnalysisOut(BaseModel):
    attribute: str
    metric: str
    variant: str
    overall_lift: float | None
    heterogeneous: bool
    simpsons_paradox: bool
    segments: list[SegmentResultOut]


class CorrectionOut(BaseModel):
    method: str
    alpha: float
    tests: int
    raw_significant: int
    adjusted_significant: int
    suppressed: int


class DecisionOut(BaseModel):
    verdict: str  # ship | do_not_ship | keep_running | untrustworthy
    reasons: list[str]


class SRMOut(BaseModel):
    p_value: float
    mismatch: bool
    observed: dict[str, int]
    expected: dict[str, float]


class ReportOut(BaseModel):
    experiment_id: str
    experiment_name: str
    status: str
    trustworthy: bool
    exposures: dict[str, int]
    excluded_units: int
    srm: SRMOut
    comparisons: list[ComparisonOut]
    guardrails: list[GuardrailOut] = []
    segments: list[SegmentAnalysisOut] = []
    correction: CorrectionOut | None = None
    decision: DecisionOut | None = None


class RunCreate(BaseModel):
    name: str
    params: dict[str, str] = {}
    experiment_id: str | None = None


class RunMetricIn(BaseModel):
    name: str
    value: float
    step: int | None = None


class RunArtifactIn(BaseModel):
    name: str
    uri: str


class RunOut(BaseModel):
    id: str
    name: str
    experiment_id: str | None
    status: str
    params: dict[str, str]
    metrics: dict[str, list[tuple[int, float]]]
    artifacts: dict[str, str]
    created_at: float
    finished_at: float | None
