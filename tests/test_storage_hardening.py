"""Storage-level integrity: dedup, exclusions, ramps, attributes, audit.

These are the failures that corrupt an experiment quietly — no
exception, no alert, just numbers that are wrong.
"""

import os

import pytest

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
from tangle.exceptions import CapacityError, StateError, ValidationError
from tangle.storage.db import Store


def _experiment(name="exp", layer="l", traffic=1.0, metrics=None, **kwargs):
    return Experiment(
        name=name,
        hypothesis="h",
        layer=layer,
        traffic=traffic,
        variants=[
            Variant(key="control", weight=1, is_control=True),
            Variant(key="treatment", weight=1),
        ],
        metrics=metrics
        or [MetricSpec(name="purchase", kind=MetricKind.CONVERSION)],
        **kwargs,
    )


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


# --------------------------- event idempotency -------------------------


def test_keyed_events_are_accepted_once(store):
    events = [
        MetricEvent("u1", "revenue", 10.0, event_key="order-1"),
        MetricEvent("u1", "revenue", 20.0, event_key="order-2"),
    ]
    first = store.record_metric_events(events)
    assert (first.accepted, first.duplicates) == (2, 0)

    # The consumer restarts and redelivers the same batch.
    second = store.record_metric_events(events)
    assert (second.accepted, second.duplicates) == (0, 2)
    assert store.unit_metric_totals("revenue", ["u1"]) == {"u1": 30.0}


def test_redelivery_with_a_changed_value_does_not_overwrite(store):
    """First write wins. A retry carrying a different amount for the same
    key is a producer bug; silently taking the newer value would make the
    total depend on delivery order."""
    store.record_metric_events([MetricEvent("u1", "revenue", 10.0, event_key="o1")])
    store.record_metric_events([MetricEvent("u1", "revenue", 999.0, event_key="o1")])
    assert store.unit_metric_totals("revenue", ["u1"]) == {"u1": 10.0}


def test_duplicates_within_a_single_batch_are_collapsed(store):
    result = store.record_metric_events(
        [
            MetricEvent("u1", "revenue", 5.0, event_key="dup"),
            MetricEvent("u1", "revenue", 5.0, event_key="dup"),
            MetricEvent("u1", "revenue", 5.0, event_key="dup"),
        ]
    )
    assert (result.accepted, result.duplicates, result.submitted) == (1, 2, 3)
    assert store.unit_metric_totals("revenue", ["u1"]) == {"u1": 5.0}


def test_unkeyed_events_still_repeat(store):
    """A user can buy the same item twice for the same price in the same
    second; without a key we must not treat that as a duplicate."""
    events = [MetricEvent("u1", "purchase", 1.0) for _ in range(3)]
    result = store.record_metric_events(events)
    assert (result.accepted, result.duplicates) == (3, 0)
    assert store.unit_metric_totals("purchase", ["u1"]) == {"u1": 3.0}


def test_keys_are_global_not_per_metric(store):
    """Keys come from the producer's own event ids, so reusing one across
    metrics is a collision, not a feature."""
    store.record_metric_events([MetricEvent("u1", "a", 1.0, event_key="k")])
    result = store.record_metric_events([MetricEvent("u1", "b", 1.0, event_key="k")])
    assert result.duplicates == 1


def test_empty_batch(store):
    result = store.record_metric_events([])
    assert (result.accepted, result.duplicates) == (0, 0)


# ------------------------------ exclusions -----------------------------


def test_exclusions_apply_to_exposures_and_metrics_together(store):
    """The invariant that keeps a bot purge from looking like an SRM: a
    unit removed from the metric numerators must also leave the exposure
    denominators."""
    exp = store.create_experiment(_experiment())
    for i in range(10):
        variant = "control" if i % 2 == 0 else "treatment"
        store.record_exposure(ExposureEvent(exp.id, f"u{i}", variant))
        store.record_metric_events([MetricEvent(f"u{i}", "purchase", 1.0)])

    assert store.exposure_counts(exp.id) == {"control": 5, "treatment": 5}

    store.exclude_unit("u0", "bot")
    store.exclude_unit("u1", "internal")

    assert store.exposure_counts(exp.id) == {"control": 4, "treatment": 4}
    units = store.exposed_units(exp.id)
    assert "u0" not in units["control"]
    assert "u1" not in units["treatment"]

    # The raw events survive; only the analysis view changes.
    assert store.exposure_counts(exp.id, include_excluded=True) == {
        "control": 5,
        "treatment": 5,
    }
    assert store.unit_metric_totals("purchase", ["u0"]) == {"u0": 1.0}


def test_exclusion_is_reversible(store):
    exp = store.create_experiment(_experiment())
    store.record_exposure(ExposureEvent(exp.id, "u1", "control"))
    store.exclude_unit("u1", "suspected bot")
    assert store.exposure_counts(exp.id) == {}
    assert store.is_excluded("u1")

    assert store.include_unit("u1") is True
    assert store.exposure_counts(exp.id) == {"control": 1}
    assert store.include_unit("u1") is False


def test_excluding_twice_updates_the_reason(store):
    store.exclude_unit("u1", "first")
    store.exclude_unit("u1", "confirmed fraud")
    assert store.excluded_units() == {"u1": "confirmed fraud"}


def test_exclusion_requires_a_unit_id(store):
    with pytest.raises(ValidationError):
        store.exclude_unit("", "reason")


# ------------------------------- ramping -------------------------------


def test_ramp_never_reassigns_an_exposed_unit(store):
    """The central ramp invariant. Everyone assigned at 5% must keep the
    exact same variant at 50%, and must still be in the experiment."""
    exp = store.create_experiment(_experiment(traffic=0.05))
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    exp = store.get_experiment(exp.id)

    units = [f"user_{i}" for i in range(20000)]
    before = {u: assign(exp, u) for u in units}
    exposed = {u: v for u, v in before.items() if v is not None}
    assert 500 < len(exposed) < 1500  # roughly 5%

    for traffic in (0.10, 0.25, 0.50):
        exp = store.ramp_experiment(exp.id, traffic)
        after = {u: assign(exp, u) for u in units}
        for unit, variant in exposed.items():
            assert after[unit] == variant, f"{unit} changed variant on ramp"

    final = {u: v for u, v in after.items() if v is not None}
    assert 9000 < len(final) < 11000  # roughly 50%
    assert set(exposed) <= set(final)


def test_ramp_extends_the_slice_upward_only(store):
    exp = store.create_experiment(_experiment(traffic=0.1))
    start = exp.bucket_start
    ramped = store.ramp_experiment(exp.id, 0.4)
    assert ramped.bucket_start == start
    assert ramped.bucket_end == pytest.approx(start + 0.4)
    assert ramped.traffic == pytest.approx(0.4)


def test_ramping_down_is_refused(store):
    """Shrinking would evict units that already saw the treatment while
    leaving their behaviour in the data."""
    exp = store.create_experiment(_experiment(traffic=0.5))
    with pytest.raises(ValidationError, match="ramp .* down"):
        store.ramp_experiment(exp.id, 0.1)


def test_ramp_to_the_same_traffic_is_a_noop(store):
    exp = store.create_experiment(_experiment(traffic=0.3))
    assert store.ramp_experiment(exp.id, 0.3).bucket_end == exp.bucket_end


def test_ramp_stops_at_a_neighbour_in_the_same_layer(store):
    """Mutual exclusion is a storage invariant, and ramping must not be
    the thing that breaks it."""
    first = store.create_experiment(_experiment(name="a", layer="L", traffic=0.2))
    second = store.create_experiment(_experiment(name="b", layer="L", traffic=0.2))
    assert second.bucket_start == pytest.approx(0.2)

    with pytest.raises(CapacityError, match="overlap"):
        store.ramp_experiment(first.id, 0.5)

    # Up to the neighbour is fine.
    assert store.ramp_experiment(first.id, 0.2).traffic == pytest.approx(0.2)

    # The one on top can still grow into the free space above it.
    assert store.ramp_experiment(second.id, 0.8).bucket_end == pytest.approx(1.0)


def test_ramp_cannot_exceed_the_layer(store):
    exp = store.create_experiment(_experiment(layer="L", traffic=0.6))
    store.create_experiment(_experiment(name="other", layer="L", traffic=0.3))
    with pytest.raises(CapacityError):
        store.ramp_experiment(exp.id, 1.0)


def test_ramp_validation(store):
    exp = store.create_experiment(_experiment(traffic=0.5))
    with pytest.raises(ValidationError, match="traffic must be"):
        store.ramp_experiment(exp.id, 1.5)
    with pytest.raises(ValidationError, match="traffic must be"):
        store.ramp_experiment(exp.id, 0.0)

    store.set_experiment_status(exp.id, ExperimentStatus.ARCHIVED)
    with pytest.raises(StateError, match="archived"):
        store.ramp_experiment(exp.id, 0.9)


def test_layer_usage_reports_disjoint_slices(store):
    store.create_experiment(_experiment(name="a", layer="L", traffic=0.3))
    store.create_experiment(_experiment(name="b", layer="L", traffic=0.3))
    usage = store.layer_usage("L")
    assert len(usage) == 2
    assert usage[0][2] <= usage[1][1] + 1e-12


# ----------------------------- attributes ------------------------------


def test_attributes_round_trip_with_their_types(store):
    store.set_unit_attributes(
        "u1", {"country": "CA", "age": 42, "beta": True, "score": 1.5}
    )
    assert store.get_unit_attributes("u1") == {
        "country": "CA",
        "age": 42,
        "beta": True,
        "score": 1.5,
    }


def test_attributes_upsert(store):
    store.set_unit_attributes("u1", {"country": "CA", "plan": "free"})
    store.set_unit_attributes("u1", {"plan": "pro"})
    assert store.get_unit_attributes("u1") == {"country": "CA", "plan": "pro"}


def test_attribute_values_over_many_units(store):
    for i in range(1200):  # crosses the 500-unit chunking boundary
        store.set_unit_attributes(f"u{i}", {"country": "CA" if i % 2 else "US"})
    values = store.attribute_values([f"u{i}" for i in range(1200)], "country")
    assert len(values) == 1200
    assert sum(1 for v in values.values() if v == "CA") == 600
    assert store.attribute_keys() == ["country"]


def test_attribute_helpers_on_empty_input(store):
    assert store.get_unit_attributes("nobody") == {}
    assert store.attribute_values([], "country") == {}
    store.set_unit_attributes("u1", {})
    assert store.get_unit_attributes("u1") == {}


# ------------------------- analysis windows ----------------------------


def test_metric_totals_respect_both_time_bounds(store):
    store.record_metric_events(
        [
            MetricEvent("u1", "rev", 1.0, timestamp=100.0),
            MetricEvent("u1", "rev", 2.0, timestamp=200.0),
            MetricEvent("u1", "rev", 4.0, timestamp=300.0),
        ]
    )
    assert store.unit_metric_totals("rev", ["u1"]) == {"u1": 7.0}
    assert store.unit_metric_totals("rev", ["u1"], since=150.0) == {"u1": 6.0}
    assert store.unit_metric_totals("rev", ["u1"], until=250.0) == {"u1": 3.0}
    assert store.unit_metric_totals(
        "rev", ["u1"], since=150.0, until=250.0
    ) == {"u1": 2.0}


# ------------------------------- audit ---------------------------------


def test_lifecycle_changes_are_audited(store):
    exp = store.create_experiment(_experiment(traffic=0.1))
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    store.ramp_experiment(exp.id, 1.0, actor="alice")
    store.set_experiment_status(exp.id, ExperimentStatus.STOPPED)

    actions = [entry["action"] for entry in store.audit_log(exp.id)]
    assert actions == ["stopped", "ramped", "running", "created"]

    ramp = next(e for e in store.audit_log(exp.id) if e["action"] == "ramped")
    assert ramp["actor"] == "alice"
    assert ramp["detail"] == {"from": 0.1, "to": 1.0}


def test_a_noop_ramp_is_not_audited(store):
    """The log should record changes, not calls."""
    exp = store.create_experiment(_experiment(traffic=1.0))
    store.ramp_experiment(exp.id, 1.0)
    assert [e["action"] for e in store.audit_log(exp.id)] == ["created"]


def test_exclusions_are_audited(store):
    store.exclude_unit("u1", "bot", actor="fraud-service")
    entry = store.audit_log("u1")[0]
    assert entry["action"] == "excluded"
    assert entry["actor"] == "fraud-service"
    assert entry["detail"]["reason"] == "bot"


def test_audit_log_is_newest_first_and_limited(store):
    for i in range(10):
        store.record_audit("thing", "x", f"action-{i}")
    entries = store.audit_log("x", limit=3)
    assert [e["action"] for e in entries] == ["action-9", "action-8", "action-7"]
    assert len(store.audit_log()) >= 10


# ---------------------- metric spec validation -------------------------


def test_ratio_metric_requires_a_denominator(store):
    with pytest.raises(ValidationError, match="needs a 'denominator'"):
        store.create_experiment(
            _experiment(
                metrics=[MetricSpec(name="ctr", kind=MetricKind.RATIO)],
            )
        )


def test_non_ratio_metric_rejects_a_denominator(store):
    with pytest.raises(ValidationError, match="not a ratio"):
        store.create_experiment(
            _experiment(
                metrics=[
                    MetricSpec(
                        name="rev",
                        kind=MetricKind.CONTINUOUS,
                        denominator="orders",
                    )
                ],
            )
        )


def test_self_referential_metrics_rejected(store):
    with pytest.raises(ValidationError, match="own denominator"):
        store.create_experiment(
            _experiment(
                metrics=[
                    MetricSpec(name="x", kind=MetricKind.RATIO, denominator="x")
                ],
            )
        )
    with pytest.raises(ValidationError, match="own CUPED covariate"):
        store.create_experiment(
            _experiment(
                name="e2",
                metrics=[
                    MetricSpec(
                        name="x", kind=MetricKind.CONTINUOUS, cuped_covariate="x"
                    )
                ],
            )
        )


def test_duplicate_metric_names_rejected(store):
    with pytest.raises(ValidationError, match="metric names must be unique"):
        store.create_experiment(
            _experiment(
                metrics=[
                    MetricSpec(name="x", kind=MetricKind.CONVERSION),
                    MetricSpec(name="x", kind=MetricKind.CONTINUOUS),
                ],
            )
        )


def test_bad_winsorize_percentile_rejected(store):
    with pytest.raises(ValidationError, match="winsorize_percentile"):
        store.create_experiment(
            _experiment(
                metrics=[
                    MetricSpec(
                        name="rev",
                        kind=MetricKind.CONTINUOUS,
                        winsorize_percentile=101.0,
                    )
                ],
            )
        )


def test_multiple_controls_rejected(store):
    with pytest.raises(ValidationError, match="at most one variant"):
        store.create_experiment(
            Experiment(
                name="e",
                hypothesis="h",
                layer="l",
                variants=[
                    Variant(key="a", weight=1, is_control=True),
                    Variant(key="b", weight=1, is_control=True),
                ],
                metrics=[MetricSpec(name="m", kind=MetricKind.CONVERSION)],
            )
        )


def test_invalid_targeting_rejected_at_creation(store):
    with pytest.raises(ValidationError, match="unknown targeting operator"):
        store.create_experiment(
            _experiment(targeting={"op": "regex", "attribute": "a", "value": "x"})
        )


def test_targeting_round_trips(store):
    rule = {"op": "in", "attribute": "country", "value": ["CA", "US"]}
    exp = store.create_experiment(_experiment(targeting=rule))
    assert store.get_experiment(exp.id).targeting == rule


def test_metric_config_round_trips(store):
    metrics = [
        MetricSpec(
            name="ctr",
            kind=MetricKind.RATIO,
            denominator="impressions",
        ),
        MetricSpec(
            name="revenue",
            kind=MetricKind.CONTINUOUS,
            cuped_covariate="revenue_pre",
            winsorize_percentile=99.0,
        ),
        MetricSpec(
            name="latency",
            kind=MetricKind.CONTINUOUS,
            is_guardrail=True,
            guardrail_margin=0.01,
            higher_is_better=False,
        ),
    ]
    exp = store.create_experiment(_experiment(metrics=metrics))
    loaded = {m.name: m for m in store.get_experiment(exp.id).metrics}
    assert loaded["ctr"].denominator == "impressions"
    assert loaded["revenue"].winsorize_percentile == 99.0
    assert loaded["latency"].is_guardrail
    assert loaded["latency"].guardrail_margin == 0.01
    assert loaded["latency"].higher_is_better is False
    assert loaded["revenue"].analysis_metrics == ["revenue", "revenue_pre"]


# ------------------------------ migration ------------------------------


def test_an_old_database_file_is_migrated_on_open(tmp_path):
    """A database created before targeting and event keys existed must
    keep working after an upgrade rather than failing on first query."""
    import sqlite3

    path = os.path.join(tmp_path, "legacy.db")
    legacy = sqlite3.connect(path)
    legacy.executescript(
        """
        CREATE TABLE experiments (
            id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE,
            hypothesis TEXT NOT NULL, layer TEXT NOT NULL, status TEXT NOT NULL,
            traffic REAL NOT NULL, bucket_start REAL NOT NULL,
            bucket_end REAL NOT NULL, salt TEXT NOT NULL, variants TEXT NOT NULL,
            metrics TEXT NOT NULL, created_at REAL NOT NULL,
            started_at REAL, stopped_at REAL
        );
        CREATE TABLE metric_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, unit_id TEXT NOT NULL,
            metric TEXT NOT NULL, value REAL NOT NULL, timestamp REAL NOT NULL
        );
        INSERT INTO metric_events (unit_id, metric, value, timestamp)
            VALUES ('u1', 'rev', 5.0, 100.0);
        """
    )
    legacy.commit()
    legacy.close()

    store = Store(path)
    try:
        assert store.unit_metric_totals("rev", ["u1"]) == {"u1": 5.0}
        # The new columns work on the migrated file.
        exp = store.create_experiment(
            _experiment(targeting={"op": "exists", "attribute": "country"})
        )
        assert store.get_experiment(exp.id).targeting is not None
        result = store.record_metric_events(
            [MetricEvent("u2", "rev", 1.0, event_key="k1")]
        )
        assert result.accepted == 1
        assert store.record_metric_events(
            [MetricEvent("u2", "rev", 1.0, event_key="k1")]
        ).duplicates == 1
    finally:
        store.close()
