"""FastAPI service exposing the platform.

`create_app(store)` is a factory so tests inject an in-memory store and
production points at a file path — no global state.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from tangle.api import schemas
from tangle.assignment.bucketing import assign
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
from tangle.storage.db import Store
from tangle.tracking.registry import RunTracker

_ERROR_CODES = {
    NotFoundError: 404,
    ValidationError: 422,
    StateError: 409,
    CapacityError: 409,
}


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
        metrics=[
            schemas.MetricSpecIn(
                name=m.name, kind=m.kind, cuped_covariate=m.cuped_covariate
            )
            for m in exp.metrics
        ],
        created_at=exp.created_at,
        started_at=exp.started_at,
        stopped_at=exp.stopped_at,
    )


def _report_out(report: ExperimentReport) -> schemas.ReportOut:
    return schemas.ReportOut(
        experiment_id=report.experiment_id,
        experiment_name=report.experiment_name,
        status=report.status,
        trustworthy=report.trustworthy,
        exposures=report.exposures,
        srm=schemas.SRMOut(
            p_value=report.srm.p_value,
            mismatch=report.srm.mismatch,
            observed=report.srm.observed,
            expected=report.srm.expected,
        ),
        comparisons=[
            schemas.ComparisonOut(
                metric=c.metric,
                variant=c.variant,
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
                cuped_applied=c.cuped_applied,
            )
            for c in report.comparisons
        ],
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

    from fastapi.responses import JSONResponse
    from tangle.exceptions import TangleError

    @app.exception_handler(TangleError)
    async def _domain_errors(request, exc: TangleError):
        for cls, code in _ERROR_CODES.items():
            if isinstance(exc, cls):
                return JSONResponse(status_code=code, content={"detail": str(exc)})
        return JSONResponse(status_code=500, content={"detail": str(exc)})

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

    # -------------------------- assignment ----------------------------

    @app.get(
        "/experiments/{experiment_id}/assignment",
        response_model=schemas.AssignmentOut,
    )
    def get_assignment(experiment_id: str, unit_id: str):
        exp = store.get_experiment(experiment_id)
        if exp.status is not ExperimentStatus.RUNNING:
            raise HTTPException(
                status_code=409,
                detail=f"experiment is {exp.status.value}, not running",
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
            experiment_id=exp.id, unit_id=unit_id, variant=variant, exposed=exposed
        )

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
    def get_results(experiment_id: str):
        return _report_out(analyzer.analyze(experiment_id))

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
