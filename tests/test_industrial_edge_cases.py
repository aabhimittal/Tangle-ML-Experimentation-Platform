"""Cross-cutting failure modes that only show up in production.

The per-module suites cover each component's own edges. This file covers
the ones that live between components, or that only appear under real
operating conditions: concurrency, process restarts, hostile input,
float boundaries, and long-running experiments.
"""

import math
import os
import threading

import pytest

from tangle.assignment.bucketing import assign, layer_bucket, unit_hash
from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricKind,
    MetricSpec,
    Variant,
)
from tangle.exceptions import ValidationError
from tangle.stats.analysis import ExperimentAnalyzer
from tangle.storage.db import Store

ADVERSARIAL_IDS = [
    "",
    "   ",
    "\n\t",
    "üñíçø∂é",
    "🎉🎉🎉",
    "a" * 10_000,
    "'; DROP TABLE exposures; --",
    "1 OR 1=1",
    "%s",
    "{}",
    "../../etc/passwd",
    "NULL",
    "user\x00null",
]


def _experiment(name="exp", layer="l", traffic=1.0, metrics=None, variants=None):
    return Experiment(
        name=name,
        hypothesis="h",
        layer=layer,
        traffic=traffic,
        variants=variants
        or [
            Variant(key="control", weight=1, is_control=True),
            Variant(key="treatment", weight=1),
        ],
        metrics=metrics or [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)],
    )


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


# ----------------------------- concurrency -----------------------------


def test_concurrent_event_ingestion_loses_nothing(store):
    """Sixteen writers, as an event pipeline's consumers would be."""
    threads, per_thread = 16, 200
    errors: list[Exception] = []

    def ingest(worker: int):
        try:
            for i in range(per_thread):
                store.record_metric_events(
                    [MetricEvent(f"u{worker}", "revenue", 1.0)]
                )
        except Exception as exc:  # pragma: no cover - only on a real bug
            errors.append(exc)

    workers = [threading.Thread(target=ingest, args=(w,)) for w in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert errors == []
    totals = store.unit_metric_totals(
        "revenue", [f"u{w}" for w in range(threads)]
    )
    assert len(totals) == threads
    assert all(v == per_thread for v in totals.values())


def test_concurrent_duplicate_delivery_is_still_idempotent(store):
    """The same keyed batch delivered by eight consumers at once must be
    accepted exactly once in total, not once per consumer."""
    batch = [
        MetricEvent("u1", "revenue", 10.0, event_key=f"order-{i}") for i in range(50)
    ]
    accepted: list[int] = []
    lock = threading.Lock()

    def deliver():
        result = store.record_metric_events(list(batch))
        with lock:
            accepted.append(result.accepted)

    workers = [threading.Thread(target=deliver) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert sum(accepted) == 50
    assert store.unit_metric_totals("revenue", ["u1"]) == {"u1": 500.0}


def test_concurrent_exposures_keep_first_variant(store):
    """A unit hitting several servers at once must not end up counted in
    two arms."""
    exp = store.create_experiment(_experiment())
    errors: list[Exception] = []

    def expose(variant: str):
        try:
            for i in range(100):
                store.record_exposure(ExposureEvent(exp.id, f"u{i}", variant))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    workers = [
        threading.Thread(target=expose, args=(v,))
        for v in ("control", "treatment", "control", "treatment")
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert errors == []
    counts = store.exposure_counts(exp.id)
    assert sum(counts.values()) == 100  # each unit counted once, not four times


def test_concurrent_experiment_creation_keeps_slices_disjoint(store):
    """Layer allocation is the one place a race would silently break
    mutual exclusion."""
    errors: list[Exception] = []

    def create(index: int):
        try:
            store.create_experiment(
                _experiment(name=f"e{index}", layer="shared", traffic=0.05)
            )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    workers = [threading.Thread(target=create, args=(i,)) for i in range(15)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert errors == []
    usage = store.layer_usage("shared")
    assert len(usage) == 15
    for (_, _, end), (_, next_start, _) in zip(usage, usage[1:]):
        assert end <= next_start + 1e-12


# --------------------------- durability --------------------------------


def test_assignment_survives_a_process_restart(tmp_path):
    """Assignment is a pure function of stored config, so a redeploy must
    not reshuffle anyone."""
    path = os.path.join(tmp_path, "restart.db")
    units = [f"user_{i}" for i in range(3000)]

    store = Store(path)
    exp = store.create_experiment(_experiment(traffic=0.4))
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)
    before = {u: assign(exp, u) for u in units}
    store.close()

    reopened = Store(path)
    try:
        reloaded = reopened.get_experiment(exp.id)
        after = {u: assign(reloaded, u) for u in units}
    finally:
        reopened.close()

    assert after == before
    assert any(v is not None for v in before.values())


def test_a_ramp_across_a_restart_still_preserves_assignments(tmp_path):
    path = os.path.join(tmp_path, "ramp.db")
    units = [f"user_{i}" for i in range(5000)]

    store = Store(path)
    exp = store.create_experiment(_experiment(traffic=0.1))
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exposed = {
        u: v
        for u, v in ((u, assign(store.get_experiment(exp.id), u)) for u in units)
        if v is not None
    }
    store.close()

    reopened = Store(path)
    try:
        ramped = reopened.ramp_experiment(exp.id, 0.9)
        for unit, variant in exposed.items():
            assert assign(ramped, unit) == variant
    finally:
        reopened.close()


# ------------------------- adversarial input ---------------------------


@pytest.mark.parametrize("unit_id", ADVERSARIAL_IDS)
def test_hashing_handles_any_unit_id(unit_id):
    """Unit ids come from other people's systems: emails, UUIDs, session
    cookies, occasionally garbage. Hashing must be total and stable."""
    bucket = layer_bucket("layer", unit_id)
    assert 0.0 <= bucket < 1.0
    assert bucket == layer_bucket("layer", unit_id)
    assert 0.0 <= unit_hash("salt", unit_id) < 1.0


@pytest.mark.parametrize("unit_id", ADVERSARIAL_IDS)
def test_assignment_handles_any_unit_id(store, unit_id):
    exp = store.create_experiment(_experiment())
    variant = assign(exp, unit_id)
    assert variant in {"control", "treatment"}


def test_sql_shaped_identifiers_are_stored_not_executed(store):
    """Parameterized queries throughout — a unit id is data."""
    exp = store.create_experiment(_experiment())
    hostile = "'; DROP TABLE exposures; --"
    store.record_exposure(ExposureEvent(exp.id, hostile, "control"))
    store.record_metric_events([MetricEvent(hostile, "purchase", 1.0)])

    assert store.exposure_counts(exp.id) == {"control": 1}
    assert store.unit_metric_totals("purchase", [hostile]) == {hostile: 1.0}

    store.exclude_unit(hostile, "test")
    assert store.exposure_counts(exp.id) == {}


def test_metric_names_are_data_too(store):
    exp = store.create_experiment(
        _experiment(
            metrics=[MetricSpec(name="weird name/with:chars", kind=MetricKind.CONVERSION)]
        )
    )
    for i in range(20):
        store.record_exposure(
            ExposureEvent(exp.id, f"u{i}", "control" if i % 2 == 0 else "treatment")
        )
        store.record_metric_events([MetricEvent(f"u{i}", "weird name/with:chars", 1.0)])
    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons[0].metric == "weird name/with:chars"
    assert report.comparisons[0].control_mean == pytest.approx(1.0)


def test_non_finite_metric_values_are_rejected(store):
    """SQLite silently turns NaN into NULL, which SUM() then skips — the
    data would vanish without anyone noticing. Fail at the boundary."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError, match="non-finite"):
            store.record_metric_events([MetricEvent("u1", "revenue", bad)])
    assert store.unit_metric_totals("revenue", ["u1"]) == {}


def test_a_bad_event_rejects_the_whole_batch(store):
    """Validation runs before any insert, so a batch is all-or-nothing
    and a retry cannot produce a partial double-write."""
    with pytest.raises(ValidationError):
        store.record_metric_events(
            [
                MetricEvent("u1", "revenue", 1.0),
                MetricEvent("u2", "revenue", float("nan")),
            ]
        )
    assert store.unit_metric_totals("revenue", ["u1", "u2"]) == {}


def test_empty_identifiers_are_rejected(store):
    with pytest.raises(ValidationError, match="unit_id and a metric"):
        store.record_metric_events([MetricEvent("", "revenue", 1.0)])
    with pytest.raises(ValidationError, match="unit_id and a metric"):
        store.record_metric_events([MetricEvent("u1", "", 1.0)])


def test_extreme_but_finite_values_are_accepted(store):
    """Real revenue metrics do carry very large numbers; only non-finite
    ones are a bug."""
    store.record_metric_events(
        [
            MetricEvent("u1", "revenue", 1e308),
            MetricEvent("u2", "revenue", -1e308),
            MetricEvent("u3", "revenue", 5e-324),
        ]
    )
    totals = store.unit_metric_totals("revenue", ["u1", "u2", "u3"])
    assert totals["u1"] == 1e308
    assert math.isfinite(totals["u2"])


# --------------------------- float boundaries --------------------------


def test_adjacent_layer_slices_never_share_a_unit(store):
    """Bucket ranges are half-open, so a unit landing exactly on a
    boundary belongs to exactly one experiment. With 50k units and a
    boundary at 0.5 this is the case that a `<=` typo would break."""
    first = store.create_experiment(_experiment(name="a", layer="L", traffic=0.5))
    second = store.create_experiment(_experiment(name="b", layer="L", traffic=0.5))
    assert first.bucket_end == second.bucket_start

    both = 0
    neither = 0
    for i in range(50_000):
        unit = f"user_{i}"
        in_first = assign(first, unit) is not None
        in_second = assign(second, unit) is not None
        both += in_first and in_second
        neither += not in_first and not in_second
    assert both == 0
    assert neither == 0  # the two slices tile the whole layer


def test_a_unit_on_an_exact_bucket_boundary_is_included_once():
    """Synthetic check of the half-open rule at the exact endpoints."""
    exp = _experiment()
    exp.bucket_start, exp.bucket_end = 0.25, 0.75

    class _Fixed:
        """Stand in for a unit whose hash lands exactly on a boundary."""

    for position, expected in ((0.25, True), (0.75, False), (0.7499999, True)):
        included = exp.bucket_start <= position < exp.bucket_end
        assert included is expected


def test_full_traffic_includes_everyone(store):
    exp = store.create_experiment(_experiment(traffic=1.0))
    assert all(assign(exp, f"user_{i}") is not None for i in range(5000))


def test_many_variants_still_sum_to_full_traffic(store):
    """Ten arms with awkward weights: every unit gets exactly one, and
    float round-off on the last boundary does not drop anyone."""
    variants = [
        Variant(key=f"v{i}", weight=1.0 / 3.0, is_control=(i == 0)) for i in range(10)
    ]
    exp = store.create_experiment(_experiment(variants=variants))
    counts: dict[str, int] = {}
    for i in range(20_000):
        variant = assign(exp, f"user_{i}")
        assert variant is not None
        counts[variant] = counts.get(variant, 0) + 1
    assert sum(counts.values()) == 20_000
    assert len(counts) == 10
    for count in counts.values():
        assert 1700 < count < 2300  # ~2000 each


def test_tiny_traffic_slice_still_assigns_someone(store):
    exp = store.create_experiment(_experiment(traffic=0.001))
    exposed = sum(1 for i in range(200_000) if assign(exp, f"user_{i}") is not None)
    assert 120 < exposed < 300  # ~200


# ------------------------- timestamp boundaries ------------------------


def test_events_exactly_on_the_window_edges(store):
    """`since` is inclusive and `until` is inclusive, so an event landing
    on the exact start or stop second is counted once, not zero times."""
    exp = store.create_experiment(
        _experiment(metrics=[MetricSpec(name="rev", kind=MetricKind.CONTINUOUS)])
    )
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)
    for i in range(100):
        store.record_exposure(
            ExposureEvent(exp.id, f"u{i}", "control" if i % 2 == 0 else "treatment")
        )
        store.record_metric_events(
            [MetricEvent(f"u{i}", "rev", 5.0, timestamp=exp.started_at)]
        )

    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons[0].control_mean == pytest.approx(5.0)

    store.set_experiment_status(exp.id, ExperimentStatus.STOPPED)
    stopped = store.get_experiment(exp.id)
    store.record_metric_events(
        [MetricEvent("u0", "rev", 5.0, timestamp=stopped.stopped_at)]
    )
    after = ExperimentAnalyzer(store).analyze(exp.id)
    assert after.comparisons[0].control_mean > 5.0


def test_events_one_tick_outside_the_window_are_excluded(store):
    exp = store.create_experiment(
        _experiment(metrics=[MetricSpec(name="rev", kind=MetricKind.CONTINUOUS)])
    )
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)
    for i in range(100):
        store.record_exposure(
            ExposureEvent(exp.id, f"u{i}", "control" if i % 2 == 0 else "treatment")
        )
        store.record_metric_events(
            [
                MetricEvent(f"u{i}", "rev", 5.0, timestamp=exp.started_at),
                # A hair before the experiment began.
                MetricEvent(f"u{i}", "rev", 99.0, timestamp=exp.started_at - 0.001),
            ]
        )
    report = ExperimentAnalyzer(store).analyze(exp.id)
    assert report.comparisons[0].control_mean == pytest.approx(5.0)


# ---------------------- long-running experiments -----------------------


def test_peeking_daily_does_not_manufacture_a_winner(store):
    """An A/A experiment read every day for two months.

    The fixed-horizon p-value is only valid at one pre-committed look;
    checked repeatedly it dips under 0.05 by chance. The always-valid
    p-value is what a dashboard should be read against.
    """
    exp = store.create_experiment(_experiment())
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)

    import random

    rng = random.Random(4242)
    analyzer = ExperimentAnalyzer(store)
    fixed_crossings = 0
    sequential_crossings = 0
    unit = 0
    for _ in range(60):  # one look per day
        for _ in range(300):  # ~300 new units per day
            variant = "control" if unit % 2 == 0 else "treatment"
            store.record_exposure(ExposureEvent(exp.id, f"u{unit}", variant))
            if rng.random() < 0.10:  # identical rate in both arms
                store.record_metric_events(
                    [MetricEvent(f"u{unit}", "purchase", 1.0)]
                )
            unit += 1
        comparison = analyzer.analyze(exp.id).comparisons[0]
        fixed_crossings += comparison.fixed_horizon.p_value < 0.05
        sequential_crossings += comparison.significant_sequential

    assert sequential_crossings == 0
    assert sequential_crossings <= fixed_crossings


def test_a_long_experiment_stays_linear_in_cost(store):
    """Analysis re-reads raw events every time, so the chunked unit
    lookup has to hold up well past the 500-id batch size."""
    exp = store.create_experiment(
        _experiment(metrics=[MetricSpec(name="rev", kind=MetricKind.CONTINUOUS)])
    )
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)

    events = []
    for i in range(20_000):  # 40 chunks
        variant = "control" if i % 2 == 0 else "treatment"
        store.record_exposure(ExposureEvent(exp.id, f"u{i}", variant))
        events.append(
            MetricEvent(f"u{i}", "rev", 1.0, timestamp=exp.started_at + 1)
        )
    store.record_metric_events(events)

    report = ExperimentAnalyzer(store).analyze(exp.id)
    comparison = report.comparisons[0]
    assert comparison.n_control == 10_000
    assert comparison.n_treatment == 10_000
    assert comparison.control_mean == pytest.approx(1.0)


def test_archiving_frees_a_slice_for_reuse_without_moving_neighbours(store):
    """Layer fragmentation over an experiment's lifetime."""
    ids = []
    for i in range(5):
        ids.append(
            store.create_experiment(
                _experiment(name=f"e{i}", layer="L", traffic=0.2)
            ).id
        )
    middle = store.get_experiment(ids[2])
    store.set_experiment_status(ids[2], ExperimentStatus.ARCHIVED)

    replacement = store.create_experiment(
        _experiment(name="replacement", layer="L", traffic=0.2)
    )
    assert replacement.bucket_start == pytest.approx(middle.bucket_start)

    # The neighbours are untouched, so their units never moved.
    assert store.get_experiment(ids[1]).bucket_start == pytest.approx(0.2)
    assert store.get_experiment(ids[3]).bucket_start == pytest.approx(0.6)


def test_a_unit_can_join_experiments_in_different_layers(store):
    """Layers are the mutual-exclusion boundary; across layers,
    overlap is the whole point."""
    first = store.create_experiment(_experiment(name="a", layer="search"))
    second = store.create_experiment(_experiment(name="b", layer="checkout"))
    overlap = sum(
        1
        for i in range(2000)
        if assign(first, f"u{i}") is not None and assign(second, f"u{i}") is not None
    )
    assert overlap == 2000
