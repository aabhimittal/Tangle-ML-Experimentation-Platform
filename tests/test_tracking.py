"""Run tracker: lifecycle, metric history, best-run query, experiment link."""

import pytest

from tangle.core.models import RunStatus
from tangle.exceptions import NotFoundError, StateError
from tangle.storage.db import Store
from tangle.tracking.registry import RunTracker

from tests.test_storage import make_exp


@pytest.fixture
def tracker():
    store = Store()
    yield RunTracker(store)
    store.close()


def test_run_lifecycle(tracker):
    run = tracker.start_run("train", params={"lr": "0.01"})
    tracker.log_params(run.id, {"depth": "6"})
    tracker.log_metric(run.id, "auc", 0.7)
    tracker.log_metric(run.id, "auc", 0.75)
    tracker.log_artifact(run.id, "model", "s3://m/1")
    finished = tracker.finish_run(run.id)
    assert finished.status is RunStatus.FINISHED
    assert finished.finished_at is not None
    assert finished.params == {"lr": "0.01", "depth": "6"}
    assert finished.metrics["auc"] == [(0, 0.7), (1, 0.75)]
    assert finished.latest_metric("auc") == 0.75
    assert finished.artifacts == {"model": "s3://m/1"}


def test_cannot_log_to_finished_run(tracker):
    run = tracker.start_run("r")
    tracker.finish_run(run.id)
    with pytest.raises(StateError):
        tracker.log_metric(run.id, "auc", 0.9)


def test_explicit_steps(tracker):
    run = tracker.start_run("r")
    tracker.log_metric(run.id, "loss", 1.0, step=10)
    tracker.log_metric(run.id, "loss", 0.5, step=20)
    assert tracker.store.get_run(run.id).metrics["loss"] == [(10, 1.0), (20, 0.5)]


def test_best_run(tracker):
    r1 = tracker.start_run("a")
    tracker.log_metric(r1.id, "auc", 0.7)
    r2 = tracker.start_run("b")
    tracker.log_metric(r2.id, "auc", 0.8)
    r3 = tracker.start_run("c")  # no metric logged

    best = tracker.best_run("auc")
    assert best is not None and best.id == r2.id
    worst = tracker.best_run("auc", maximize=False)
    assert worst is not None and worst.id == r1.id
    assert tracker.best_run("nonexistent") is None


def test_experiment_link(tracker):
    exp = tracker.store.create_experiment(make_exp())
    run = tracker.start_run("linked", experiment_id=exp.id)
    assert [r.id for r in tracker.store.list_runs(exp.id)] == [run.id]
    with pytest.raises(NotFoundError):
        tracker.start_run("bad", experiment_id="exp_missing")
