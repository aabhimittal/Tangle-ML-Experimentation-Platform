"""Store: round-trips, lifecycle rules, layer capacity, event semantics."""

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
from tangle.exceptions import CapacityError, NotFoundError, StateError, ValidationError
from tangle.storage.db import Store


def make_exp(name="exp1", layer="L", traffic=1.0):
    return Experiment(
        name=name,
        hypothesis="h",
        layer=layer,
        traffic=traffic,
        variants=[
            Variant(key="control", weight=1, is_control=True),
            Variant(key="treatment", weight=1),
        ],
        metrics=[MetricSpec(name="conv", kind=MetricKind.CONVERSION)],
    )


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


def test_experiment_roundtrip(store):
    created = store.create_experiment(make_exp())
    loaded = store.get_experiment(created.id)
    assert loaded.name == "exp1"
    assert loaded.variants[0].is_control
    assert loaded.metrics[0].kind is MetricKind.CONVERSION
    assert (loaded.bucket_start, loaded.bucket_end) == (0.0, 1.0)


def test_validation_rules(store):
    bad = make_exp()
    bad.variants = bad.variants[:1]
    with pytest.raises(ValidationError):
        store.create_experiment(bad)
    bad2 = make_exp(name="x")
    bad2.traffic = 1.5
    with pytest.raises(ValidationError):
        store.create_experiment(bad2)
    bad3 = make_exp(name="y")
    bad3.metrics = []
    with pytest.raises(ValidationError):
        store.create_experiment(bad3)


def test_layer_capacity_allocation(store):
    a = store.create_experiment(make_exp(name="a", traffic=0.5))
    b = store.create_experiment(make_exp(name="b", traffic=0.5))
    assert (a.bucket_start, a.bucket_end) == (0.0, 0.5)
    assert (b.bucket_start, b.bucket_end) == (0.5, 1.0)
    with pytest.raises(CapacityError):
        store.create_experiment(make_exp(name="c", traffic=0.1))
    # A different layer has its own space.
    c = store.create_experiment(make_exp(name="c2", layer="M", traffic=1.0))
    assert (c.bucket_start, c.bucket_end) == (0.0, 1.0)


def test_archived_experiment_frees_slice(store):
    a = store.create_experiment(make_exp(name="a", traffic=1.0))
    with pytest.raises(CapacityError):
        store.create_experiment(make_exp(name="b", traffic=0.5))
    store.set_experiment_status(a.id, ExperimentStatus.ARCHIVED)
    b = store.create_experiment(make_exp(name="b", traffic=0.5))
    assert (b.bucket_start, b.bucket_end) == (0.0, 0.5)


def test_lifecycle_transitions(store):
    exp = store.create_experiment(make_exp())
    exp = store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    assert exp.started_at is not None
    exp = store.set_experiment_status(exp.id, ExperimentStatus.STOPPED)
    assert exp.stopped_at is not None
    with pytest.raises(StateError):
        store.set_experiment_status(exp.id, ExperimentStatus.STOPPED)
    # draft -> stopped is illegal
    other = store.create_experiment(make_exp(name="o", layer="M"))
    with pytest.raises(StateError):
        store.set_experiment_status(other.id, ExperimentStatus.STOPPED)


def test_missing_entities(store):
    with pytest.raises(NotFoundError):
        store.get_experiment("exp_nope")
    with pytest.raises(NotFoundError):
        store.get_run("run_nope")


def test_first_exposure_wins(store):
    exp = store.create_experiment(make_exp())
    store.record_exposure(ExposureEvent(exp.id, "u1", "control"))
    store.record_exposure(ExposureEvent(exp.id, "u1", "treatment"))
    assert store.exposure_counts(exp.id) == {"control": 1}


def test_metric_totals_and_time_filter(store):
    store.record_metric_events(
        [
            MetricEvent(unit_id="u1", metric="rev", value=5.0, timestamp=100.0),
            MetricEvent(unit_id="u1", metric="rev", value=7.0, timestamp=200.0),
            MetricEvent(unit_id="u2", metric="rev", value=1.0, timestamp=200.0),
        ]
    )
    assert store.unit_metric_totals("rev", ["u1", "u2", "u3"]) == {
        "u1": 12.0,
        "u2": 1.0,
    }
    assert store.unit_metric_totals("rev", ["u1"], since=150.0) == {"u1": 7.0}
    assert store.unit_metric_totals("rev", []) == {}
