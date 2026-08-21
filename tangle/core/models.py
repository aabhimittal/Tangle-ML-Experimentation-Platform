"""Domain models.

Plain dataclasses, deliberately free of storage or web-framework concerns:
the storage layer serializes them, the API layer wraps them in pydantic
schemas, and the stats layer only ever sees raw event values.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


class ExperimentStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    STOPPED = "stopped"
    ARCHIVED = "archived"


class MetricKind(str, Enum):
    # Binary conversion: each unit contributes 0/1, analyzed as a proportion.
    CONVERSION = "conversion"
    # Continuous value: each unit contributes a sum of event values (e.g.
    # revenue per user), analyzed with Welch's t-test.
    CONTINUOUS = "continuous"
    # Ratio of two per-unit sums (clicks/impressions). The analysis unit
    # differs from the randomization unit, so it needs delta-method
    # variance rather than a plain t-test; see stats.ratio.
    RATIO = "ratio"


class RunStatus(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class Variant:
    key: str  # e.g. "control", "treatment"
    weight: float  # relative traffic weight within the experiment, > 0
    description: str = ""
    is_control: bool = False


@dataclass
class MetricSpec:
    name: str
    kind: MetricKind
    # Optional pre-experiment covariate metric used for CUPED adjustment.
    cuped_covariate: str | None = None
    # RATIO only: the metric supplying the per-unit denominator.
    denominator: str | None = None
    # Cap values at this pooled percentile before testing. Heavy-tailed
    # metrics (revenue, session length) need it; leaving it None keeps
    # the raw metric.
    winsorize_percentile: float | None = None
    # Relative effect the team wants to be able to detect — the practical
    # significance threshold. A flat result only means "no effect" once
    # the experiment could actually have seen a change this big;
    # until then it means "not yet". None falls back to
    # analysis.DEFAULT_TARGET_MDE.
    minimum_detectable_effect: float | None = None
    # Guardrails are tested for non-inferiority against a margin instead
    # of for a significant difference — see stats.guardrails.
    is_guardrail: bool = False
    # Tolerated degradation, relative to the control mean (0.01 = 1%).
    guardrail_margin: float = 0.0
    # Orientation: False for latency, crash rate, unsubscribes.
    higher_is_better: bool = True

    @property
    def analysis_metrics(self) -> list[str]:
        """Every event metric this spec reads."""
        names = [self.name]
        for extra in (self.denominator, self.cuped_covariate):
            if extra:
                names.append(extra)
        return names


@dataclass
class Experiment:
    name: str
    hypothesis: str
    layer: str
    variants: list[Variant]
    metrics: list[MetricSpec]
    # Fraction of the layer's traffic this experiment claims, in (0, 1].
    traffic: float = 1.0
    id: str = field(default_factory=lambda: new_id("exp"))
    status: ExperimentStatus = ExperimentStatus.DRAFT
    # Disjoint slice of the layer's [0, 1) bucket space, allocated by the
    # store when the experiment is created. Units hashing outside the slice
    # are never exposed to this experiment.
    bucket_start: float = 0.0
    bucket_end: float = 0.0
    salt: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Eligibility rule (see assignment.targeting). None targets everyone.
    targeting: dict | None = None
    created_at: float = field(default_factory=now)
    started_at: float | None = None
    stopped_at: float | None = None

    @property
    def analysis_end(self) -> float | None:
        """Upper bound for outcome events.

        Once an experiment stops, its report must stop moving. Late
        events keep arriving for days afterwards — retries, batch
        uploads, offline clients — and letting them accumulate means a
        conclusion that quietly changes after the decision was made.
        """
        return self.stopped_at

    @property
    def control_key(self) -> str:
        for v in self.variants:
            if v.is_control:
                return v.key
        return self.variants[0].key

    def variant_weights(self) -> dict[str, float]:
        total = sum(v.weight for v in self.variants)
        return {v.key: v.weight / total for v in self.variants}


@dataclass
class ExposureEvent:
    experiment_id: str
    unit_id: str
    variant: str
    timestamp: float = field(default_factory=now)


@dataclass
class MetricEvent:
    unit_id: str
    metric: str
    value: float
    timestamp: float = field(default_factory=now)
    # Producer-supplied idempotency key. When set, the store accepts the
    # event at most once, so an at-least-once pipeline redelivering a
    # batch cannot double-count it. When absent, repeats are kept — a
    # unit really can trigger the same metric twice.
    event_key: str | None = None


@dataclass
class Run:
    """A tracked ML run (training job, offline eval, ...)."""

    name: str
    id: str = field(default_factory=lambda: new_id("run"))
    experiment_id: str | None = None  # optional link to an online experiment
    status: RunStatus = RunStatus.RUNNING
    params: dict[str, str] = field(default_factory=dict)
    # metric name -> list of (step, value), preserving history
    metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)  # name -> URI/path
    created_at: float = field(default_factory=now)
    finished_at: float | None = None

    def latest_metric(self, name: str) -> float | None:
        history = self.metrics.get(name)
        if not history:
            return None
        return history[-1][1]
