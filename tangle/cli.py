"""Tangle CLI.

    tangle serve  [--db tangle.db] [--port 8000]   run the API server
    tangle demo   [--db tangle.db]                 seed + simulate an experiment
    tangle results EXPERIMENT_ID [--db tangle.db]  print an analysis report

The demo simulates a realistic ranking-model A/B test end to end
(pre-experiment covariate data, deterministic assignment, conversion +
revenue events with a true treatment effect) and prints the report, so a
fresh clone can see the whole platform work in one command.
"""

from __future__ import annotations

import argparse
import random

from tangle.assignment.bucketing import assign
from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricKind,
    MetricSpec,
    Variant,
)
from tangle.stats.analysis import ExperimentAnalyzer, ExperimentReport
from tangle.storage.db import Store
from tangle.tracking.registry import RunTracker


def _print_report(report: ExperimentReport) -> None:
    print(f"\n=== {report.experiment_name} ({report.experiment_id}) ===")
    print(f"status: {report.status}   exposures: {report.exposures}")
    srm_flag = "MISMATCH — results untrustworthy!" if report.srm.mismatch else "ok"
    print(f"SRM check: p={report.srm.p_value:.4f} [{srm_flag}]")
    for c in report.comparisons:
        lift = f"{c.relative_lift:+.2%}" if c.relative_lift is not None else "n/a"
        stars = "*" if c.fixed_horizon.significant else " "
        cuped = " (CUPED)" if c.cuped_applied else ""
        print(
            f"  {c.metric:<18} {c.variant:<12} "
            f"control={c.control_mean:.4f} treatment={c.treatment_mean:.4f} "
            f"lift={lift}{cuped}"
        )
        print(
            f"    fixed-horizon p={c.fixed_horizon.p_value:.4g}{stars} "
            f"CI=[{c.fixed_horizon.ci_low:.4f}, {c.fixed_horizon.ci_high:.4f}]  "
            f"always-valid p={c.sequential_p:.4g}"
        )


def demo(db_path: str) -> str:
    rng = random.Random(42)
    store = Store(db_path)

    exp = store.create_experiment(
        Experiment(
            name="ranker-v2-rollout",
            hypothesis="The v2 ranking model lifts conversion and revenue per visitor.",
            layer="search-ranking",
            traffic=1.0,
            variants=[
                Variant(key="control", weight=1, is_control=True,
                        description="v1 ranker"),
                Variant(key="treatment", weight=1, description="v2 ranker"),
            ],
            metrics=[
                MetricSpec(name="purchase", kind=MetricKind.CONVERSION),
                MetricSpec(
                    name="revenue",
                    kind=MetricKind.CONTINUOUS,
                    cuped_covariate="revenue_pre",
                ),
            ],
        )
    )

    # Link a training run to the experiment, MLflow-style.
    tracker = RunTracker(store)
    run = tracker.start_run(
        "train-ranker-v2",
        params={"lr": "0.003", "depth": "8", "features": "v2-embeddings"},
        experiment_id=exp.id,
    )
    for step, auc in enumerate([0.71, 0.74, 0.762, 0.771]):
        tracker.log_metric(run.id, "val_auc", auc, step=step)
    tracker.log_artifact(run.id, "model", "s3://models/ranker-v2/model.pkl")
    tracker.finish_run(run.id)

    units = [f"user_{i}" for i in range(6000)]

    # Pre-experiment revenue (CUPED covariate), correlated with in-experiment
    # spend via a per-user propensity.
    propensity = {u: rng.gammavariate(2.0, 1.0) for u in units}
    pre_events = [
        MetricEvent(unit_id=u, metric="revenue_pre", value=propensity[u] * 10)
        for u in units
    ]
    store.record_metric_events(pre_events)

    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)

    # Simulate traffic: deterministic assignment, then behavior with a real
    # treatment effect (+1.5pp conversion, +6% revenue).
    events: list[MetricEvent] = []
    for u in units:
        variant = assign(exp, u)
        if variant is None:
            continue
        store.record_exposure(
            ExposureEvent(experiment_id=exp.id, unit_id=u, variant=variant)
        )
        base_cr = 0.10 + min(0.15, 0.02 * propensity[u])
        cr = base_cr + (0.015 if variant == "treatment" else 0.0)
        if rng.random() < cr:
            events.append(MetricEvent(unit_id=u, metric="purchase", value=1.0))
            spend = propensity[u] * 12 * (1.06 if variant == "treatment" else 1.0)
            events.append(
                MetricEvent(
                    unit_id=u, metric="revenue", value=rng.gauss(spend, spend * 0.3)
                )
            )
    store.record_metric_events(events)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    _print_report(report)
    print(
        f"\nlinked training run {run.id}: "
        f"val_auc={store.get_run(run.id).latest_metric('val_auc')}"
    )
    store.close()
    return exp.id


def results(db_path: str, experiment_id: str) -> None:
    store = Store(db_path)
    _print_report(ExperimentAnalyzer(store).analyze(experiment_id))
    store.close()


def serve(db_path: str, host: str, port: int) -> None:
    import uvicorn

    from tangle.api.app import create_app

    uvicorn.run(create_app(Store(db_path)), host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tangle")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="run the API server")
    p_serve.add_argument("--db", default="tangle.db")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_demo = sub.add_parser("demo", help="seed and simulate a demo experiment")
    p_demo.add_argument("--db", default="tangle.db")

    p_results = sub.add_parser("results", help="print an experiment report")
    p_results.add_argument("experiment_id")
    p_results.add_argument("--db", default="tangle.db")

    args = parser.parse_args(argv)
    if args.command == "serve":
        serve(args.db, args.host, args.port)
    elif args.command == "demo":
        demo(args.db)
    elif args.command == "results":
        results(args.db, args.experiment_id)


if __name__ == "__main__":
    main()
