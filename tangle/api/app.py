"""FastAPI service exposing the platform.

`create_app(store)` is a factory so tests inject an in-memory store and
production points at a file path — no global state.
"""

from __future__ import annotations

import math

from fastapi import FastAPI, HTTPException, Query

from tangle.api import schemas
from tangle.assignment.bandit import ArmStats, thompson_allocation
from tangle.assignment.bucketing import assign
from tangle.assignment.targeting import describe, evaluate
from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricSpec,
    RunStatus,
    Variant,
)
from tangle.exceptions import (
    CapacityError,
    NotFoundError,
    StateError,
    ValidationError,
)
from tangle.stats.analysis import ExperimentAnalyzer, ExperimentReport
from tangle.stats.power import sample_size_proportion
from tangle.storage.db import Store
from tangle.tracking.registry import RunTracker

_ERROR_CODES = {
    NotFoundError: 404,
    ValidationError: 422,
    StateError: 409,
    CapacityError: 409,
}


def _json_safe(value):
    """Recursively replace values the JSON encoder would choke on.

    Non-finite floats and arbitrary exception objects both turn up inside
    pydantic validation errors.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool, type(None))):
        return value
    return str(value)


def _experiment_out(exp: Experiment) -> schemas.ExperimentOut:
    return schemas.ExperimentOut(
        id=exp.id,
        name=exp.name,
        hypothesis=exp.hypothesis,
        layer=exp.layer,
        status=exp.status,
        traffic=exp.traffic,
        bucket_start=exp.bucket_start,
        bucket_end=exp.bucket_end,
        variants=[schemas.VariantIn(**vars(v)) for v in exp.variants],
        metrics=[schemas.MetricSpecIn(**vars(m)) for m in exp.metrics],
        targeting=exp.targeting,
        targeting_description=describe(exp.targeting),
        created_at=exp.created_at,
        started_at=exp.started_at,
        stopped_at=exp.stopped_at,
    )


def _comparison_out(c) -> schemas.ComparisonOut:
    return schemas.ComparisonOut(
        metric=c.metric,
        variant=c.variant,
        kind=c.kind,
        control_mean=c.control_mean,
        treatment_mean=c.treatment_mean,
        relative_lift=c.relative_lift,
        fixed_horizon=schemas.TestResultOut(
            estimate=c.fixed_horizon.estimate,
            ci_low=c.fixed_horizon.ci_low,
            ci_high=c.fixed_horizon.ci_high,
            p_value=c.fixed_horizon.p_value,
            significant=c.fixed_horizon.significant,
        ),
        sequential_p=c.sequential_p,
        significant_sequential=c.significant_sequential,
        significant=c.significant,
        adjusted_p=c.adjusted_p,
        conclusive=c.conclusive,
        n_control=c.n_control,
        n_treatment=c.n_treatment,
        mde_absolute=c.mde_absolute,
        mde_relative=c.mde_relative,
        target_mde=c.target_mde,
        cuped_applied=c.cuped_applied,
        winsorize_cap=c.winsorize_cap,
        outliers=(
            schemas.OutlierOut(
                max_value=c.outliers.max_value,
                top_unit_share=c.outliers.top_unit_share,
                top_percent_share=c.outliers.top_percent_share,
                heavy_tailed=c.outliers.heavy_tailed,
                cap=c.outliers.cap,
                capped_units=c.outliers.capped_units,
                mass_removed=c.outliers.mass_removed,
            )
            if c.outliers
            else None
        ),
        bayes=(
            schemas.BayesOut(
                prob_treatment_better=c.bayes.prob_treatment_better,
                expected_loss_ship=c.bayes.expected_loss_ship,
                expected_loss_keep=c.bayes.expected_loss_keep,
                credible_low=c.bayes.credible_low,
                credible_high=c.bayes.credible_high,
            )
            if c.bayes
            else None
        ),
    )


def _report_out(report: ExperimentReport) -> schemas.ReportOut:
    return schemas.ReportOut(
        experiment_id=report.experiment_id,
        experiment_name=report.experiment_name,
        status=report.status,
        trustworthy=report.trustworthy,
        exposures=report.exposures,
        excluded_units=report.excluded_units,
        srm=schemas.SRMOut(
            p_value=report.srm.p_value,
            mismatch=report.srm.mismatch,
            observed=report.srm.observed,
            expected=report.srm.expected,
        ),
        comparisons=[_comparison_out(c) for c in report.comparisons],
        guardrails=[
            schemas.GuardrailOut(
                metric=g.metric,
                verdict=g.verdict.value,
                blocks_launch=g.blocks_launch,
                harm=g.harm,
                harm_low=g.harm_low,
                harm_high=g.harm_high,
                margin=g.margin,
                p_value=g.p_value,
                required_units_per_group=g.required_units_per_group,
            )
            for g in report.guardrails
        ],
        segments=[
            schemas.SegmentAnalysisOut(
                attribute=s.attribute,
                metric=s.metric,
                variant=s.variant,
                overall_lift=s.overall_lift,
                heterogeneous=s.heterogeneous,
                simpsons_paradox=s.simpsons_paradox,
                segments=[
                    schemas.SegmentResultOut(
                        value=r.value,
                        n_control=r.n_control,
                        n_treatment=r.n_treatment,
                        control_mean=r.control_mean,
                        treatment_mean=r.treatment_mean,
                        relative_lift=r.relative_lift,
                        p_value=r.p_value,
                    )
                    for r in s.segments
                ],
            )
            for s in report.segments
        ],
        correction=(
            schemas.CorrectionOut(
                method=report.correction.method,
                alpha=report.correction.alpha,
                tests=report.correction.tests,
                raw_significant=report.correction.raw_significant,
                adjusted_significant=report.correction.adjusted_significant,
                suppressed=report.correction.suppressed,
            )
            if report.correction
            else None
        ),
        decision=(
            schemas.DecisionOut(
                verdict=report.decision.verdict.value,
                reasons=report.decision.reasons,
            )
            if report.decision
            else None
        ),
    )


def _run_out(run) -> schemas.RunOut:
    return schemas.RunOut(
        id=run.id,
        name=run.name,
        experiment_id=run.experiment_id,
        status=run.status.value,
        params=run.params,
        metrics=run.metrics,
        artifacts=run.artifacts,
        created_at=run.created_at,
        finished_at=run.finished_at,
    )


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store()
    analyzer = ExperimentAnalyzer(store)
    tracker = RunTracker(store)
    app = FastAPI(title="Tangle", version="0.1.0")
    app.state.store = store

    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from tangle.exceptions import TangleError

    @app.exception_handler(TangleError)
    async def _domain_errors(request, exc: TangleError):
        for cls, code in _ERROR_CODES.items():
            if isinstance(exc, cls):
                return JSONResponse(status_code=code, content={"detail": str(exc)})
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def _validation_errors(request, exc: RequestValidationError):
        """Return a 422 that can actually be serialized.

        A validation error echoes the offending input back to the client.
        When that input is a NaN or an Infinity — which plenty of JSON
        encoders emit even though the spec forbids them — the default
        handler cannot encode its own error response and the request
        fails with a 500 instead of the 422 it earned.
        """
        return JSONResponse(
            status_code=422, content={"detail": _json_safe(exc.errors())}
        )

    # -------------------------- experiments ---------------------------

    @app.post("/experiments", response_model=schemas.ExperimentOut, status_code=201)
    def create_experiment(body: schemas.ExperimentCreate):
        exp = Experiment(
            name=body.name,
            hypothesis=body.hypothesis,
            layer=body.layer,
            traffic=body.traffic,
            variants=[Variant(**v.model_dump()) for v in body.variants],
            metrics=[MetricSpec(**m.model_dump()) for m in body.metrics],
            targeting=body.targeting,
        )
        return _experiment_out(store.create_experiment(exp))

    @app.get("/experiments", response_model=list[schemas.ExperimentOut])
    def list_experiments():
        return [_experiment_out(e) for e in store.list_experiments()]

    @app.get("/experiments/{experiment_id}", response_model=schemas.ExperimentOut)
    def get_experiment(experiment_id: str):
        return _experiment_out(store.get_experiment(experiment_id))

    @app.post("/experiments/{experiment_id}/start", response_model=schemas.ExperimentOut)
    def start_experiment(experiment_id: str):
        return _experiment_out(
            store.set_experiment_status(experiment_id, ExperimentStatus.RUNNING)
        )

    @app.post("/experiments/{experiment_id}/stop", response_model=schemas.ExperimentOut)
    def stop_experiment(experiment_id: str):
        return _experiment_out(
            store.set_experiment_status(experiment_id, ExperimentStatus.STOPPED)
        )

    @app.post("/experiments/{experiment_id}/ramp", response_model=schemas.ExperimentOut)
    def ramp_experiment(experiment_id: str, body: schemas.RampRequest):
        return _experiment_out(
            store.ramp_experiment(experiment_id, body.traffic, actor=body.actor)
        )

    @app.get("/experiments/{experiment_id}/audit", response_model=list[schemas.AuditEntryOut])
    def experiment_audit(experiment_id: str, limit: int = 100):
        store.get_experiment(experiment_id)  # 404 if unknown
        return [schemas.AuditEntryOut(**e) for e in store.audit_log(experiment_id, limit)]

    # -------------------------- assignment ----------------------------

    def _assign(exp: Experiment, unit_id: str, attributes: dict):
        if exp.status is not ExperimentStatus.RUNNING:
            raise HTTPException(
                status_code=409,
                detail=f"experiment is {exp.status.value}, not running",
            )
        if attributes:
            store.set_unit_attributes(unit_id, attributes)

        # Targeting is checked before bucketing, and an ineligible unit is
        # never logged: it was not in the experiment, and recording it
        # would dilute both arms with users who could not respond to the
        # treatment.
        if not evaluate(exp.targeting, attributes):
            return schemas.AssignmentOut(
                experiment_id=exp.id,
                unit_id=unit_id,
                variant=None,
                exposed=False,
                eligible=False,
            )

        variant = assign(exp, unit_id)
        exposed = variant is not None
        if exposed:
            store.record_exposure(
                ExposureEvent(
                    experiment_id=exp.id, unit_id=unit_id, variant=variant
                )
            )
        return schemas.AssignmentOut(
            experiment_id=exp.id,
            unit_id=unit_id,
            variant=variant,
            exposed=exposed,
            eligible=True,
        )

    @app.get(
        "/experiments/{experiment_id}/assignment",
        response_model=schemas.AssignmentOut,
    )
    def get_assignment(experiment_id: str, unit_id: str):
        """Assignment for an experiment with no targeting context.

        Use the POST form when the experiment targets on attributes — a
        rule evaluated against an empty context excludes everyone.
        """
        return _assign(store.get_experiment(experiment_id), unit_id, {})

    @app.post(
        "/experiments/{experiment_id}/assignment",
        response_model=schemas.AssignmentOut,
    )
    def post_assignment(experiment_id: str, body: schemas.AssignmentRequest):
        return _assign(
            store.get_experiment(experiment_id), body.unit_id, body.attributes
        )

    # ---------------------------- exclusions --------------------------

    @app.post("/units/{unit_id}/exclude", status_code=204)
    def exclude_unit(unit_id: str, body: schemas.ExcludeRequest):
        store.exclude_unit(unit_id, body.reason, actor=body.actor)

    @app.delete("/units/{unit_id}/exclude")
    def include_unit(unit_id: str):
        return {"was_excluded": store.include_unit(unit_id)}

    @app.get("/units/excluded", response_model=list[schemas.ExcludedUnitOut])
    def list_excluded_units():
        return [
            schemas.ExcludedUnitOut(unit_id=u, reason=r)
            for u, r in sorted(store.excluded_units().items())
        ]

    # ---------------------------- events ------------------------------

    @app.post("/events", status_code=202, response_model=schemas.IngestOut)
    def ingest_events(body: schemas.MetricEventBatch):
        events = [
            MetricEvent(
                unit_id=e.unit_id,
                metric=e.metric,
                value=e.value,
                event_key=e.event_key,
                **({"timestamp": e.timestamp} if e.timestamp is not None else {}),
            )
            for e in body.events
        ]
        result = store.record_metric_events(events)
        return schemas.IngestOut(
            accepted=result.accepted,
            duplicates=result.duplicates,
            submitted=result.submitted,
        )

    # ---------------------------- results -----------------------------

    @app.get("/experiments/{experiment_id}/results", response_model=schemas.ReportOut)
    def get_results(
        experiment_id: str,
        segment_by: list[str] | None = Query(default=None),
    ):
        return _report_out(analyzer.analyze(experiment_id, segment_by=segment_by))

    # --------------------------- planning ------------------------------

    @app.post("/power/sample-size", response_model=schemas.SampleSizeOut)
    def compute_sample_size(body: schemas.SampleSizeRequest):
        try:
            plan = sample_size_proportion(
                baseline_rate=body.baseline_rate,
                relative_effect=body.relative_effect,
                alpha=body.alpha,
                power=body.power,
                allocation_ratio=body.allocation_ratio,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return schemas.SampleSizeOut(
            n_control=plan.n_control,
            n_treatment=plan.n_treatment,
            total=plan.total,
            absolute_effect=plan.absolute_effect,
            relative_effect=plan.relative_effect,
            alpha=plan.alpha,
            power=plan.power,
        )

    @app.post("/bandit/allocation", response_model=schemas.AllocationOut)
    def compute_allocation(body: schemas.AllocationRequest):
        allocation = thompson_allocation(
            {
                key: ArmStats(successes=a.successes, trials=a.trials)
                for key, a in body.arms.items()
            },
            floor=body.floor,
            draws=body.draws,
            seed=body.seed,
        )
        return schemas.AllocationOut(
            weights=allocation.weights,
            best_arm=allocation.best_arm(),
            floor=allocation.floor,
            draws=allocation.draws,
        )

    # ------------------------------ runs -------------------------------

    @app.post("/runs", response_model=schemas.RunOut, status_code=201)
    def create_run(body: schemas.RunCreate):
        return _run_out(
            tracker.start_run(
                body.name, params=body.params, experiment_id=body.experiment_id
            )
        )

    @app.get("/runs", response_model=list[schemas.RunOut])
    def list_runs(experiment_id: str | None = None):
        return [_run_out(r) for r in store.list_runs(experiment_id)]

    @app.get("/runs/{run_id}", response_model=schemas.RunOut)
    def get_run(run_id: str):
        return _run_out(store.get_run(run_id))

    @app.post("/runs/{run_id}/metrics", response_model=schemas.RunOut)
    def log_run_metric(run_id: str, body: schemas.RunMetricIn):
        return _run_out(tracker.log_metric(run_id, body.name, body.value, body.step))

    @app.post("/runs/{run_id}/params", response_model=schemas.RunOut)
    def log_run_params(run_id: str, body: dict[str, str]):
        return _run_out(tracker.log_params(run_id, body))

    @app.post("/runs/{run_id}/artifacts", response_model=schemas.RunOut)
    def log_run_artifact(run_id: str, body: schemas.RunArtifactIn):
        return _run_out(tracker.log_artifact(run_id, body.name, body.uri))

    @app.post("/runs/{run_id}/finish", response_model=schemas.RunOut)
    def finish_run(run_id: str, status: str = "finished"):
        return _run_out(tracker.finish_run(run_id, RunStatus(status)))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app
