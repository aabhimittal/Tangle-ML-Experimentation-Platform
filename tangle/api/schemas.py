"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field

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


class ExperimentCreate(BaseModel):
    name: str
    hypothesis: str
    layer: str = "default"
    traffic: float = Field(default=1.0, gt=0, le=1)
    variants: list[VariantIn]
    metrics: list[MetricSpecIn]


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
    created_at: float
    started_at: float | None
    stopped_at: float | None


class AssignmentOut(BaseModel):
    experiment_id: str
    unit_id: str
    variant: str | None  # None => unit not in this experiment
    exposed: bool


class MetricEventIn(BaseModel):
    unit_id: str
    metric: str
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


class ComparisonOut(BaseModel):
    metric: str
    variant: str
    control_mean: float
    treatment_mean: float
    relative_lift: float | None
    fixed_horizon: TestResultOut
    sequential_p: float
    significant_sequential: bool
    cuped_applied: bool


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
    srm: SRMOut
    comparisons: list[ComparisonOut]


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
