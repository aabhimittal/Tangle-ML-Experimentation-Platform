"""End-to-end analysis: ratio metrics, guardrails, correction, segments,
and the decision the report hands back.

Most of these build the exposure table directly rather than going
through hash assignment, because the interesting cases are the ones
where the population is deliberately lopsided.
"""

import random

import pytest

from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricKind,
    MetricSpec,
    Variant,
)
from tangle.stats.analysis import DecisionVerdict, ExperimentAnalyzer
from tangle.stats.guardrails import GuardrailVerdict
from tangle.storage.db import Store

VARIANTS = [
    Variant(key="control", weight=1, is_control=True),
    Variant(key="treatment", weight=1),
]


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


def _make(store, metrics, variants=None, **kwargs):
    exp = store.create_experiment(
        Experiment(
            name=kwargs.pop("name", "exp"),
            hypothesis="h",
            layer=kwargs.pop("layer", "l"),
            variants=variants or list(VARIANTS),
            metrics=metrics,
            **kwargs,
        )
    )
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    return store.get_experiment(exp.id)


def _expose(store, exp, unit, variant, attributes=None):
    store.record_exposure(ExposureEvent(exp.id, unit, variant))
    if attributes:
        store.set_unit_attributes(unit, attributes)


def _emit(store, unit, metric, value=1.0, timestamp=None):
    store.record_metric_events(
        [
            MetricEvent(
                unit, metric, value,
                **({"timestamp": timestamp} if timestamp is not None else {}),
            )
        ]
    )


# ----------------------------- ratio metrics ---------------------------


def test_ratio_metric_flows_through_the_analyzer(store):
    exp = _make(
        store,
        [
            MetricSpec(
                name="clicks", kind=MetricKind.RATIO, denominator="impressions"
            )
        ],
    )
    rng = random.Random(3)
    for i in range(2000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        impressions = rng.randint(1, 20)
        rate = 0.20 + (0.06 if variant == "treatment" else 0.0)
        clicks = sum(1 for _ in range(impressions) if rng.random() < rate)
        _emit(store, f"u{i}", "impressions", float(impressions))
        if clicks:
            _emit(store, f"u{i}", "clicks", float(clicks))

    report = ExperimentAnalyzer(store).analyze(exp.id)
    comparison = report.comparisons[0]
    assert comparison.kind is MetricKind.RATIO
    assert comparison.control_mean == pytest.approx(0.20, abs=0.03)
    assert comparison.treatment_mean > comparison.control_mean
    assert comparison.significant
    assert comparison.bayes is not None
    assert comparison.bayes.prob_treatment_better > 0.99


def test_ratio_metric_with_no_denominator_data_is_skipped(store):
    """Before any impressions arrive the ratio is undefined; the report
    must omit it rather than raising on the results endpoint."""
    exp = _make(
        store,
        [MetricSpec(name="clicks", kind=MetricKind.RATIO, denominator="impressions")],
    )
    for i in range(100):
        _expose(store, exp, f"u{i}", "control" if i % 2 else "treatment")
    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons == []
    assert report.decision.verdict is DecisionVerdict.KEEP_RUNNING


# --------------------------- outliers/winsorizing ----------------------


def test_winsorization_tames_a_whale(store):
    """Heavy-tailed revenue with a real +8% effect, and one user in the
    control arm who spends 500k.

    Raw, that single unit owns most of the variance: the experiment can
    only resolve a 256% change, and the point estimate reports a 90%
    *regression* that never happened. Capped at the pooled 99th
    percentile, the same data recovers the real effect.
    """
    metrics_raw = [MetricSpec(name="revenue", kind=MetricKind.CONTINUOUS)]
    metrics_capped = [
        MetricSpec(
            name="revenue", kind=MetricKind.CONTINUOUS, winsorize_percentile=99.0
        )
    ]
    reports = []
    for index, metrics in enumerate((metrics_raw, metrics_capped)):
        exp = _make(store, metrics, name=f"e{index}", layer=f"L{index}")
        rng = random.Random(11)
        for i in range(8000):
            variant = "control" if i % 2 == 0 else "treatment"
            _expose(store, exp, f"e{index}_u{i}", variant)
            base = rng.lognormvariate(2.0, 1.0)
            if variant == "treatment":
                base *= 1.08
            _emit(store, f"e{index}_u{i}", "revenue", base)
        # A single whale, in the control arm.
        _emit(store, f"e{index}_u0", "revenue", 500_000.0)
        reports.append(ExperimentAnalyzer(store).analyze(exp.id))

    raw, capped = (r.comparisons[0] for r in reports)
    assert raw.outliers is not None and raw.outliers.heavy_tailed
    assert raw.winsorize_cap is None
    assert capped.winsorize_cap is not None
    assert capped.outliers.capped_units >= 1
    assert capped.outliers.mass_removed > 0

    # Raw: no resolution, and a wildly misleading point estimate.
    assert raw.mde_relative > 1.0
    assert raw.relative_lift < -0.5
    assert not raw.significant

    # Capped: the real effect, at usable resolution.
    assert capped.mde_relative < 0.10
    assert capped.relative_lift == pytest.approx(0.08, abs=0.03)
    assert capped.significant
    assert capped.mde_absolute < raw.mde_absolute / 50


def test_outlier_diagnostics_reported_even_without_capping(store):
    exp = _make(store, [MetricSpec(name="revenue", kind=MetricKind.CONTINUOUS)])
    for i in range(200):
        _expose(store, exp, f"u{i}", "control" if i % 2 == 0 else "treatment")
        _emit(store, f"u{i}", "revenue", 10.0)
    report = ExperimentAnalyzer(store).analyze(exp.id)
    diagnostics = report.comparisons[0].outliers
    assert diagnostics is not None
    assert not diagnostics.heavy_tailed
    assert diagnostics.cap is None


# ------------------------------ guardrails -----------------------------


def _guardrail_experiment(store, name, layer, margin=0.01):
    return _make(
        store,
        [
            MetricSpec(name="purchase", kind=MetricKind.CONVERSION),
            MetricSpec(
                name="latency",
                kind=MetricKind.CONTINUOUS,
                is_guardrail=True,
                guardrail_margin=margin,
                higher_is_better=False,
            ),
        ],
        name=name,
        layer=layer,
    )


def test_a_breached_guardrail_blocks_a_winning_experiment(store):
    """The success metric wins clearly and the launch is still refused."""
    exp = _guardrail_experiment(store, "breach", "L1")
    rng = random.Random(4)
    for i in range(6000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < (0.14 if variant == "treatment" else 0.10):
            _emit(store, f"u{i}", "purchase", 1.0)
        latency = 100.0 + (12.0 if variant == "treatment" else 0.0)
        _emit(store, f"u{i}", "latency", rng.gauss(latency, 5.0))

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons[0].significant  # purchase clearly up
    guardrail = report.guardrails[0]
    assert guardrail.verdict is GuardrailVerdict.FAIL
    assert report.decision.verdict is DecisionVerdict.DO_NOT_SHIP
    assert "breached" in report.decision.reasons[0]


def test_an_unresolved_guardrail_also_blocks(store):
    """The insidious case: too little data to say anything about latency.
    A two-sided test would report "no significant change" and the launch
    would proceed."""
    exp = _guardrail_experiment(store, "unresolved", "L2", margin=0.05)
    rng = random.Random(9)
    for i in range(400):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < (0.30 if variant == "treatment" else 0.10):
            _emit(store, f"u{i}", "purchase", 1.0)
        # Latency is noisy enough that 200 units per arm resolve nothing.
        _emit(store, f"u{i}", "latency", rng.gauss(100.0, 80.0))

    report = ExperimentAnalyzer(store).analyze(exp.id)
    guardrail = report.guardrails[0]
    assert guardrail.verdict is GuardrailVerdict.INCONCLUSIVE
    assert not guardrail.breached  # no evidence of harm...
    assert guardrail.blocks_launch  # ...and no evidence of safety either
    assert report.decision.verdict is DecisionVerdict.DO_NOT_SHIP
    assert "unresolved" in report.decision.reasons[0]
    assert guardrail.required_units_per_group is not None


def test_a_safe_guardrail_lets_a_win_through(store):
    exp = _guardrail_experiment(store, "safe", "L3")
    rng = random.Random(6)
    for i in range(8000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < (0.13 if variant == "treatment" else 0.10):
            _emit(store, f"u{i}", "purchase", 1.0)
        _emit(store, f"u{i}", "latency", rng.gauss(100.0, 3.0))

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.guardrails[0].verdict is GuardrailVerdict.PASS
    assert report.decision.verdict is DecisionVerdict.SHIP


def test_guardrails_are_excluded_from_the_correction_family(store):
    """Correcting guardrails would make them harder to trip, which is
    backwards."""
    exp = _guardrail_experiment(store, "family", "L4")
    rng = random.Random(2)
    for i in range(2000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < 0.10:
            _emit(store, f"u{i}", "purchase", 1.0)
        _emit(store, f"u{i}", "latency", rng.gauss(100.0, 3.0))

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert [c.metric for c in report.comparisons] == ["purchase"]
    assert [g.metric for g in report.guardrails] == ["latency"]
    # One success metric only, so no family to correct.
    assert report.correction is None


# --------------------------- multiple testing --------------------------


def test_many_null_metrics_do_not_produce_a_winner(store):
    """Twelve metrics, no effect on any of them. Raw p-values will throw
    up the occasional sub-0.05; the corrected report must not call it."""
    metric_names = [f"m{i}" for i in range(12)]
    exp = _make(
        store,
        [MetricSpec(name=n, kind=MetricKind.CONVERSION) for n in metric_names],
    )
    rng = random.Random(2718)
    for i in range(3000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        for name in metric_names:
            if rng.random() < 0.10:
                _emit(store, f"u{i}", name, 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert len(report.comparisons) == 12
    assert report.correction is not None
    assert report.correction.tests == 12
    assert all(c.adjusted_p is not None for c in report.comparisons)
    assert all(c.adjusted_p >= c.fixed_horizon.p_value for c in report.comparisons)
    assert not any(c.significant for c in report.comparisons)
    assert report.decision.verdict is not DecisionVerdict.SHIP


def test_a_real_effect_survives_correction(store):
    exp = _make(
        store,
        [MetricSpec(name=f"m{i}", kind=MetricKind.CONVERSION) for i in range(6)],
    )
    rng = random.Random(31)
    for i in range(6000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        # m0 has a large real effect; the rest are null.
        if rng.random() < (0.16 if variant == "treatment" else 0.10):
            _emit(store, f"u{i}", "m0", 1.0)
        for j in range(1, 6):
            if rng.random() < 0.10:
                _emit(store, f"u{i}", f"m{j}", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    winner = next(c for c in report.comparisons if c.metric == "m0")
    assert winner.significant
    assert report.decision.verdict is DecisionVerdict.SHIP


# --------------------------- power and nulls ---------------------------


def test_an_underpowered_null_says_keep_running(store):
    """The distinction that makes a null readable: 200 units cannot rule
    out anything, so the answer is 'not yet', not 'no'."""
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    rng = random.Random(8)
    for i in range(200):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < 0.10:
            _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    comparison = report.comparisons[0]
    assert not comparison.significant
    assert not comparison.conclusive
    assert comparison.mde_relative > 0.3  # could only have seen a huge lift
    assert report.decision.verdict is DecisionVerdict.KEEP_RUNNING
    assert "not resolved" in report.decision.reasons[0]


def test_a_well_powered_null_says_do_not_ship(store):
    """Same null data as above with 200x the traffic and a 10% practical
    threshold: now the flatness is a finding rather than an absence."""
    exp = _make(
        store,
        [
            MetricSpec(
                name="purchase",
                kind=MetricKind.CONVERSION,
                minimum_detectable_effect=0.10,
            )
        ],
    )
    rng = random.Random(8)
    for i in range(80000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < 0.10:
            _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    comparison = report.comparisons[0]
    assert not comparison.significant
    assert comparison.mde_relative < 0.10  # resolved against the target
    assert comparison.conclusive
    assert report.decision.verdict is DecisionVerdict.DO_NOT_SHIP
    assert "flat" in report.decision.reasons[0]


def test_the_practical_threshold_decides_whether_a_null_is_resolved(store):
    """Identical data, two different declared thresholds. Whether a flat
    result means 'no effect' or 'not yet' is a product question, and the
    metric spec is where it gets answered."""
    exp = _make(
        store,
        [
            MetricSpec(
                name="loose",
                kind=MetricKind.CONVERSION,
                minimum_detectable_effect=0.20,
            ),
            MetricSpec(
                name="strict",
                kind=MetricKind.CONVERSION,
                minimum_detectable_effect=0.01,
            ),
        ],
    )
    rng = random.Random(77)
    for i in range(20000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        for name in ("loose", "strict"):
            if rng.random() < 0.10:
                _emit(store, f"u{i}", name, 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    by_metric = {c.metric: c for c in report.comparisons}
    assert by_metric["loose"].mde_relative == pytest.approx(
        by_metric["strict"].mde_relative, rel=0.2
    )
    assert by_metric["loose"].conclusive
    assert not by_metric["strict"].conclusive


# ------------------------------- segments ------------------------------


def test_simpsons_paradox_is_detected(store):
    """Treatment wins in every segment and loses overall.

    Desktop converts at 50%, mobile at 10%. Both arms have 1100 units, so
    there is no top-level SRM to catch it — but the treatment arm is
    almost entirely mobile and the control arm almost entirely desktop,
    which is what a botched ramp leaves behind. The pooled number, the
    one everybody reads, says treatment lost by 60%.
    """
    exp = _make(
        store,
        [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)],
    )

    def cohort(prefix, variant, segment, n, conversions):
        for i in range(n):
            unit = f"{prefix}{i}"
            _expose(store, exp, unit, variant, {"platform": segment})
            if i < conversions:
                _emit(store, unit, "purchase", 1.0)

    cohort("dc", "control", "desktop", 1000, 500)  # 50.0%
    cohort("dt", "treatment", "desktop", 100, 55)  # 55.0%
    cohort("mc", "control", "mobile", 100, 10)  # 10.0%
    cohort("mt", "treatment", "mobile", 1000, 150)  # 15.0%

    report = ExperimentAnalyzer(store).analyze(exp.id, segment_by=["platform"])

    # No sample-ratio mismatch: 1100 units in each arm.
    assert not report.srm.mismatch
    assert report.exposures == {"control": 1100, "treatment": 1100}

    overall = report.comparisons[0]
    assert overall.relative_lift < -0.5  # pooled: treatment "lost" badly

    analysis = report.segments[0]
    assert analysis.attribute == "platform"
    assert {s.value for s in analysis.segments} == {"desktop", "mobile"}
    assert all(s.relative_lift > 0 for s in analysis.segments)
    assert analysis.simpsons_paradox
    assert not analysis.heterogeneous  # segments agree; the pooled view lies


def test_consistent_segments_are_not_flagged(store):
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    rng = random.Random(15)
    for i in range(4000):
        variant = "control" if i % 2 == 0 else "treatment"
        platform = "ios" if i % 4 < 2 else "android"
        _expose(store, exp, f"u{i}", variant, {"platform": platform})
        if rng.random() < (0.13 if variant == "treatment" else 0.10):
            _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id, segment_by=["platform"])
    analysis = report.segments[0]
    assert len(analysis.segments) == 2
    assert not analysis.simpsons_paradox


def test_heterogeneous_effects_are_visible(store):
    """Treatment helps iOS and hurts Android — the pooled number averages
    them into nothing."""
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])

    def cohort(prefix, variant, platform, n, conversions):
        for i in range(n):
            unit = f"{prefix}{i}"
            _expose(store, exp, unit, variant, {"platform": platform})
            if i < conversions:
                _emit(store, unit, "purchase", 1.0)

    cohort("ic", "control", "ios", 2000, 200)  # 10%
    cohort("it", "treatment", "ios", 2000, 400)  # 20%
    cohort("ac", "control", "android", 2000, 200)  # 10%
    cohort("at", "treatment", "android", 2000, 100)  # 5%

    report = ExperimentAnalyzer(store).analyze(exp.id, segment_by=["platform"])
    analysis = report.segments[0]
    assert analysis.heterogeneous
    assert not analysis.simpsons_paradox
    by_value = {s.value: s for s in analysis.segments}
    assert by_value["ios"].relative_lift > 0
    assert by_value["android"].relative_lift < 0


def test_tiny_segments_are_skipped(store):
    """A three-user segment produces a dramatic lift and no information."""
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    rng = random.Random(1)
    for i in range(600):
        variant = "control" if i % 2 == 0 else "treatment"
        platform = "web" if i < 594 else "fridge"
        _expose(store, exp, f"u{i}", variant, {"platform": platform})
        if rng.random() < 0.2:
            _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id, segment_by=["platform"])
    assert {s.value for s in report.segments[0].segments} == {"web"}


def test_segmenting_by_an_unknown_attribute_is_harmless(store):
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    for i in range(100):
        _expose(store, exp, f"u{i}", "control" if i % 2 == 0 else "treatment")
        _emit(store, f"u{i}", "purchase", 1.0)
    report = ExperimentAnalyzer(store).analyze(exp.id, segment_by=["nonexistent"])
    assert report.segments == []


# ------------------------- population integrity ------------------------


def test_excluded_units_leave_both_sides_of_the_report(store):
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    for i in range(1000):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        _emit(store, f"u{i}", "purchase", 1.0)

    # A bot farm, all of it in the treatment arm, all of it converting.
    for i in range(1000, 1200):
        _expose(store, exp, f"bot{i}", "treatment")
        _emit(store, f"bot{i}", "purchase", 1.0)

    before = ExperimentAnalyzer(store).analyze(exp.id)
    assert before.srm.mismatch  # 500 vs 700 — the split is visibly wrong

    for i in range(1000, 1200):
        store.exclude_unit(f"bot{i}", "bot")

    after = ExperimentAnalyzer(store).analyze(exp.id)
    assert after.exposures == {"control": 500, "treatment": 500}
    assert not after.srm.mismatch
    assert after.excluded_units == 200
    assert after.trustworthy


def test_srm_makes_the_whole_report_untrustworthy(store):
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    for i in range(900):
        _expose(store, exp, f"c{i}", "control")
        _emit(store, f"c{i}", "purchase", 1.0)
    for i in range(300):
        _expose(store, exp, f"t{i}", "treatment")

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert not report.trustworthy
    assert report.decision.verdict is DecisionVerdict.UNTRUSTWORTHY
    assert "sample ratio mismatch" in report.decision.reasons[0]


def test_late_events_do_not_move_a_stopped_experiment(store):
    """Once stopped, a report is a record. Retries and batch uploads keep
    arriving for days; letting them in means the conclusion changes after
    the decision was made."""
    exp = _make(store, [MetricSpec(name="revenue", kind=MetricKind.CONTINUOUS)])
    for i in range(400):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        _emit(store, f"u{i}", "revenue", 10.0, timestamp=exp.started_at + 1)

    store.set_experiment_status(exp.id, ExperimentStatus.STOPPED)
    stopped = store.get_experiment(exp.id)
    before = ExperimentAnalyzer(store).analyze(exp.id)

    # A very late, very large batch lands only in the treatment arm.
    for i in range(1, 400, 2):
        _emit(store, f"u{i}", "revenue", 5000.0, timestamp=stopped.stopped_at + 86400)

    after = ExperimentAnalyzer(store).analyze(exp.id)
    assert after.comparisons[0].treatment_mean == pytest.approx(
        before.comparisons[0].treatment_mean
    )


def test_pre_experiment_events_are_excluded_from_outcomes(store):
    exp = _make(store, [MetricSpec(name="revenue", kind=MetricKind.CONTINUOUS)])
    for i in range(200):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        _emit(store, f"u{i}", "revenue", 999.0, timestamp=exp.started_at - 3600)
        _emit(store, f"u{i}", "revenue", 5.0, timestamp=exp.started_at + 1)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons[0].control_mean == pytest.approx(5.0)


# ------------------------------ degenerate -----------------------------


def test_an_experiment_with_no_data_reports_cleanly(store):
    exp = _make(store, [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)])
    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.exposures == {}
    assert report.comparisons == []
    assert report.trustworthy
    assert report.decision.verdict is DecisionVerdict.KEEP_RUNNING


def test_a_metric_nobody_triggered_does_not_break_the_report(store):
    exp = _make(
        store,
        [
            MetricSpec(name="purchase", kind=MetricKind.CONVERSION),
            MetricSpec(name="never_happens", kind=MetricKind.CONVERSION),
        ],
    )
    for i in range(400):
        variant = "control" if i % 2 == 0 else "treatment"
        _expose(store, exp, f"u{i}", variant)
        _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    empty = next(c for c in report.comparisons if c.metric == "never_happens")
    assert empty.control_mean == 0.0
    assert empty.relative_lift is None
    assert empty.mde_relative is None


def test_multi_variant_experiment_compares_each_against_control(store):
    exp = _make(
        store,
        [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)],
        variants=[
            Variant(key="control", weight=1, is_control=True),
            Variant(key="b", weight=1),
            Variant(key="c", weight=1),
        ],
    )
    rng = random.Random(12)
    rates = {"control": 0.10, "b": 0.14, "c": 0.10}
    for i in range(9000):
        variant = ["control", "b", "c"][i % 3]
        _expose(store, exp, f"u{i}", variant)
        if rng.random() < rates[variant]:
            _emit(store, f"u{i}", "purchase", 1.0)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert {c.variant for c in report.comparisons} == {"b", "c"}
    assert report.correction.tests == 2
    winner = next(c for c in report.comparisons if c.variant == "b")
    flat = next(c for c in report.comparisons if c.variant == "c")
    assert winner.significant
    assert not flat.significant
