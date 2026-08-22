"""Tangle CLI.

    tangle serve   [--db tangle.db] [--port 8000]      run the API server
    tangle demo    [--db tangle.db]                    seed + simulate an experiment
    tangle results EXPERIMENT_ID [--segment-by ATTR]   print an analysis report
    tangle ramp    EXPERIMENT_ID TRAFFIC               increase traffic share
    tangle exclude UNIT_ID [--reason ...]              drop a unit from analysis
    tangle audit   EXPERIMENT_ID                       show change history
    tangle plan    BASELINE EFFECT                     sample-size calculator

The demo simulates a realistic ranking-model rollout end to end —
targeting, a 10%-to-100% ramp, conversion, heavy-tailed revenue with a
CUPED covariate, a clicks-per-impression ratio metric, a latency
guardrail, a scraper farm that has to be excluded, and a segment
breakdown — so a fresh clone can see the whole platform work in one
command.
"""

from __future__ import annotations

import argparse
import random
import sys
import time

from tangle.assignment.bucketing import assign
from tangle.assignment.targeting import evaluate
from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricKind,
    MetricSpec,
    Variant,
)
from tangle.exceptions import TangleError
from tangle.stats.analysis import ExperimentAnalyzer, ExperimentReport
from tangle.stats.power import sample_size_proportion
from tangle.storage.db import Store
from tangle.tracking.registry import RunTracker


def _print_report(report: ExperimentReport) -> None:
    print(f"\n=== {report.experiment_name} ({report.experiment_id}) ===")
    excluded = (
        f"   excluded: {report.excluded_units}" if report.excluded_units else ""
    )
    print(f"status: {report.status}   exposures: {report.exposures}{excluded}")
    srm_flag = "MISMATCH — results untrustworthy!" if report.srm.mismatch else "ok"
    print(f"SRM check: p={report.srm.p_value:.4f} [{srm_flag}]")

    for c in report.comparisons:
        lift = f"{c.relative_lift:+.2%}" if c.relative_lift is not None else "n/a"
        stars = "*" if c.significant else " "
        notes = "".join(
            [
                " (CUPED)" if c.cuped_applied else "",
                f" (capped@{c.winsorize_cap:.1f})" if c.winsorize_cap else "",
            ]
        )
        print(
            f"  {c.metric:<18} {c.variant:<12} "
            f"control={c.control_mean:.4f} treatment={c.treatment_mean:.4f} "
            f"lift={lift}{notes}"
        )
        adjusted = (
            f" adjusted p={c.adjusted_p:.4g}" if c.adjusted_p is not None else ""
        )
        print(
            f"    fixed-horizon p={c.fixed_horizon.p_value:.4g}{stars}{adjusted} "
            f"CI=[{c.fixed_horizon.ci_low:.4f}, {c.fixed_horizon.ci_high:.4f}]  "
            f"always-valid p={c.sequential_p:.4g}"
        )
        resolution = (
            f"detectable at {c.mde_relative:.2%} (target {c.target_mde:.2%})"
            if c.mde_relative is not None
            else f"detectable at {c.mde_absolute:.4g} absolute"
        )
        print(f"    n={c.n_control}/{c.n_treatment}  {resolution}")
        if c.bayes is not None:
            print(
                f"    P(treatment better)={c.bayes.prob_treatment_better:.1%}  "
                f"expected loss if shipped={c.bayes.expected_loss_ship:.4g}"
            )
        if c.outliers is not None and c.outliers.heavy_tailed:
            print(
                f"    heavy tail: largest unit holds "
                f"{c.outliers.top_unit_share:.1%} of the metric"
            )

    for g in report.guardrails:
        marker = {"pass": "ok", "fail": "BREACHED", "inconclusive": "UNRESOLVED"}[
            g.verdict.value
        ]
        print(
            f"  guardrail {g.metric:<16} [{marker}] harm={g.harm:+.4g} "
            f"(margin {g.margin:.4g}, worst case {g.harm_high:+.4g})"
        )
        if g.required_units_per_group:
            print(
                f"    ~{g.required_units_per_group} units per group would "
                "resolve it"
            )

    for s in report.segments:
        flag = " SIMPSON'S PARADOX" if s.simpsons_paradox else (
            " heterogeneous" if s.heterogeneous else ""
        )
        overall = f"{s.overall_lift:+.2%}" if s.overall_lift is not None else "n/a"
        print(f"  by {s.attribute} — {s.metric} (pooled {overall}){flag}")
        for segment in s.segments:
            seg_lift = (
                f"{segment.relative_lift:+.2%}"
                if segment.relative_lift is not None
                else "n/a"
            )
            print(
                f"    {segment.value:<14} n={segment.n_control}/"
                f"{segment.n_treatment} lift={seg_lift} p={segment.p_value:.4g}"
            )

    if report.correction and report.correction.suppressed:
        print(
            f"  {report.correction.suppressed} of "
            f"{report.correction.raw_significant} nominally significant "
            f"result(s) did not survive {report.correction.method} correction"
        )

    if report.decision:
        print(f"\ndecision: {report.decision.verdict.value.upper()}")
        for reason in report.decision.reasons:
            print(f"  - {reason}")


def demo(db_path: str, population: int = 25000) -> str:
    rng = random.Random(42)
    store = Store(db_path)

    exp = store.create_experiment(
        Experiment(
            name="ranker-v2-rollout",
            hypothesis="The v2 ranking model lifts conversion and revenue per visitor.",
            layer="search-ranking",
            # Start small; the demo ramps to full traffic below, the way a
            # real rollout would.
            traffic=0.1,
            variants=[
                Variant(key="control", weight=1, is_control=True,
                        description="v1 ranker"),
                Variant(key="treatment", weight=1, description="v2 ranker"),
            ],
            # Only logged-in shoppers on the mobile apps.
            targeting={
                "op": "and",
                "rules": [
                    {"op": "in", "attribute": "platform", "value": ["ios", "android"]},
                    {"op": "eq", "attribute": "logged_in", "value": True},
                ],
            },
            metrics=[
                MetricSpec(name="purchase", kind=MetricKind.CONVERSION),
                MetricSpec(
                    name="revenue",
                    kind=MetricKind.CONTINUOUS,
                    cuped_covariate="revenue_pre",
                    # Revenue is heavy-tailed; cap the top 1% so one whale
                    # cannot decide the experiment.
                    winsorize_percentile=99.0,
                    minimum_detectable_effect=0.03,
                ),
                # Clicks per impression: the analysis unit is the
                # impression, the randomization unit is the visitor.
                MetricSpec(
                    name="clicks",
                    kind=MetricKind.RATIO,
                    denominator="impressions",
                ),
                # A latency regression past 2% blocks the launch.
                MetricSpec(
                    name="latency_ms",
                    kind=MetricKind.CONTINUOUS,
                    is_guardrail=True,
                    guardrail_margin=0.02,
                    higher_is_better=False,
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

    units = [f"user_{i}" for i in range(population)]

    # Population context: platform drives both the targeting rule and the
    # segment breakdown at the end.
    platforms = {}
    for u in units:
        draw = rng.random()
        platforms[u] = "ios" if draw < 0.4 else ("android" if draw < 0.8 else "web")
    logged_in = {u: rng.random() < 0.85 for u in units}
    for u in units:
        store.set_unit_attributes(
            u, {"platform": platforms[u], "logged_in": logged_in[u]}
        )

    # Pre-experiment revenue (CUPED covariate), correlated with in-experiment
    # spend via a per-user propensity.
    propensity = {u: rng.gammavariate(2.0, 1.0) for u in units}
    store.record_metric_events(
        [
            MetricEvent(unit_id=u, metric="revenue_pre", value=propensity[u] * 10)
            for u in units
        ]
    )

    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    # Ramp 10% -> 100%. Everyone already assigned keeps their variant.
    store.ramp_experiment(exp.id, 1.0, actor="demo")
    exp = store.get_experiment(exp.id)

    # Simulate traffic: eligibility, then deterministic assignment, then
    # behaviour with a real treatment effect (+1.5pp conversion, +6%
    # revenue, +2pp click rate, and a small latency cost).
    events: list[MetricEvent] = []
    for u in units:
        attributes = {"platform": platforms[u], "logged_in": logged_in[u]}
        if not evaluate(exp.targeting, attributes):
            continue
        variant = assign(exp, u)
        if variant is None:
            continue
        treated = variant == "treatment"
        store.record_exposure(
            ExposureEvent(experiment_id=exp.id, unit_id=u, variant=variant)
        )

        base_cr = 0.10 + min(0.15, 0.02 * propensity[u])
        if rng.random() < base_cr + (0.015 if treated else 0.0):
            events.append(MetricEvent(unit_id=u, metric="purchase", value=1.0))
            spend = propensity[u] * 12 * (1.06 if treated else 1.0)
            events.append(
                MetricEvent(
                    unit_id=u, metric="revenue", value=rng.gauss(spend, spend * 0.3)
                )
            )

        impressions = rng.randint(1, 25)
        click_rate = min(0.9, 0.18 + 0.03 * propensity[u] + (0.02 if treated else 0))
        clicks = sum(1 for _ in range(impressions) if rng.random() < click_rate)
        events.append(
            MetricEvent(unit_id=u, metric="impressions", value=float(impressions))
        )
        if clicks:
            events.append(MetricEvent(unit_id=u, metric="clicks", value=float(clicks)))

        events.append(
            MetricEvent(
                unit_id=u,
                metric="latency_ms",
                value=rng.gauss(180.0 + (1.5 if treated else 0.0), 12.0),
            )
        )

    # A scraper farm that converts on everything, caught after the fact.
    for i in range(300):
        bot = f"bot_{i}"
        store.record_exposure(
            ExposureEvent(experiment_id=exp.id, unit_id=bot, variant="treatment")
        )
        events.append(MetricEvent(unit_id=bot, metric="purchase", value=1.0))
        events.append(MetricEvent(unit_id=bot, metric="impressions", value=50.0))
        events.append(MetricEvent(unit_id=bot, metric="clicks", value=50.0))
        events.append(MetricEvent(unit_id=bot, metric="latency_ms", value=180.0))

    # One whale, to show what winsorization is protecting against.
    events.append(MetricEvent(unit_id=units[0], metric="revenue", value=250_000.0))

    store.record_metric_events(events)

    analyzer = ExperimentAnalyzer(store)
    print("\n--- before excluding the scraper farm ---")
    _print_report(analyzer.analyze(exp.id))

    for i in range(300):
        store.exclude_unit(f"bot_{i}", "scraper farm", actor="fraud-review")

    print("\n--- after excluding the scraper farm ---")
    _print_report(analyzer.analyze(exp.id, segment_by=["platform"]))

    print(
        f"\nlinked training run {run.id}: "
        f"val_auc={store.get_run(run.id).latest_metric('val_auc')}"
    )
    store.close()
    return exp.id


def results(
    db_path: str, experiment_id: str, segment_by: list[str] | None = None
) -> None:
    store = Store(db_path)
    _print_report(
        ExperimentAnalyzer(store).analyze(experiment_id, segment_by=segment_by)
    )
    store.close()


def ramp(db_path: str, experiment_id: str, traffic: float) -> None:
    store = Store(db_path)
    exp = store.ramp_experiment(experiment_id, traffic, actor="cli")
    print(
        f"{exp.name}: traffic now {exp.traffic:.2%} "
        f"(bucket slice [{exp.bucket_start:.4f}, {exp.bucket_end:.4f}))"
    )
    store.close()


def exclude(db_path: str, unit_id: str, reason: str) -> None:
    store = Store(db_path)
    store.exclude_unit(unit_id, reason, actor="cli")
    print(f"excluded {unit_id} ({reason})")
    store.close()


def audit(db_path: str, experiment_id: str, limit: int) -> None:
    store = Store(db_path)
    for entry in store.audit_log(experiment_id, limit):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(entry["timestamp"]))
        detail = ", ".join(f"{k}={v}" for k, v in entry["detail"].items())
        print(f"{stamp}  {entry['actor']:<16} {entry['action']:<10} {detail}")
    store.close()


def plan(baseline: float, effect: float, power: float, alpha: float) -> None:
    """Sample size for an experiment that does not exist yet."""
    result = sample_size_proportion(
        baseline_rate=baseline, relative_effect=effect, alpha=alpha, power=power
    )
    print(
        f"baseline {baseline:.2%}, detecting a {effect:+.1%} relative change "
        f"at {power:.0%} power (alpha={alpha}):"
    )
    print(
        f"  {result.n_control} control + {result.n_treatment} treatment = "
        f"{result.total} units"
    )
    print(f"  absolute effect: {result.absolute_effect:.5f}")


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
    p_results.add_argument(
        "--segment-by",
        action="append",
        metavar="ATTRIBUTE",
        help="break the report out by a stored unit attribute (repeatable)",
    )

    p_ramp = sub.add_parser("ramp", help="increase an experiment's traffic share")
    p_ramp.add_argument("experiment_id")
    p_ramp.add_argument("traffic", type=float, help="new share of the layer, in (0, 1]")
    p_ramp.add_argument("--db", default="tangle.db")

    p_exclude = sub.add_parser(
        "exclude", help="drop a unit from analysis without deleting its data"
    )
    p_exclude.add_argument("unit_id")
    p_exclude.add_argument("--reason", default="manual exclusion")
    p_exclude.add_argument("--db", default="tangle.db")

    p_audit = sub.add_parser("audit", help="show an experiment's change history")
    p_audit.add_argument("experiment_id")
    p_audit.add_argument("--limit", type=int, default=100)
    p_audit.add_argument("--db", default="tangle.db")

    p_plan = sub.add_parser("plan", help="sample size for a planned experiment")
    p_plan.add_argument("baseline", type=float, help="baseline rate, e.g. 0.10")
    p_plan.add_argument("effect", type=float, help="relative effect, e.g. 0.05")
    p_plan.add_argument("--power", type=float, default=0.8)
    p_plan.add_argument("--alpha", type=float, default=0.05)

    args = parser.parse_args(argv)
    # Domain errors are expected outcomes at the command line (ramping the
    # wrong way, naming a missing experiment), not crashes. Report them as
    # a message and a non-zero exit rather than a traceback.
    try:
        if args.command == "serve":
            serve(args.db, args.host, args.port)
        elif args.command == "demo":
            demo(args.db)
        elif args.command == "results":
            results(args.db, args.experiment_id, args.segment_by)
        elif args.command == "ramp":
            ramp(args.db, args.experiment_id, args.traffic)
        elif args.command == "exclude":
            exclude(args.db, args.unit_id, args.reason)
        elif args.command == "audit":
            audit(args.db, args.experiment_id, args.limit)
        elif args.command == "plan":
            plan(args.baseline, args.effect, args.power, args.alpha)
    except (TangleError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
