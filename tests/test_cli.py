"""CLI commands, including the demo that a fresh clone runs first."""

import os

import pytest

from tangle.cli import main
from tangle.storage.db import Store


@pytest.fixture
def db(tmp_path):
    return os.path.join(tmp_path, "cli.db")


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory):
    """One demo run shared by the tests that only read its output.

    The demo simulates tens of thousands of units; running it per test
    dominates the suite's wall clock for no extra coverage.
    """
    from tangle.cli import demo

    path = os.path.join(tmp_path_factory.mktemp("demo"), "demo.db")
    demo(path)
    store = Store(path)
    experiment_id = store.list_experiments()[0].id
    store.close()
    return path, experiment_id


def test_plan_prints_a_sample_size(capsys):
    main(["plan", "0.10", "0.05"])
    out = capsys.readouterr().out
    assert "57764 control" in out
    assert "115528 units" in out


def test_plan_rejects_an_impossible_effect(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["plan", "0.6", "2.0"])
    assert exit_info.value.code == 1
    assert "error:" in capsys.readouterr().err


def test_demo_runs_end_to_end(db, capsys):
    main(["demo", "--db", db])
    out = capsys.readouterr().out

    # Exercises targeting, ramping, every metric kind, the guardrail,
    # exclusions, and the segment breakdown in one pass.
    assert "before excluding the scraper farm" in out
    assert "after excluding the scraper farm" in out
    assert "guardrail latency_ms" in out
    assert "by platform" in out
    assert "decision:" in out
    assert "linked training run" in out

    store = Store(db)
    try:
        experiment_id = store.list_experiments()[0].id
        # The ramp happened and is on the record.
        exp = store.get_experiment(experiment_id)
        assert exp.traffic == pytest.approx(1.0)
        assert any(e["action"] == "ramped" for e in store.audit_log(experiment_id))
        # Targeting kept web and logged-out traffic out entirely.
        assert exp.targeting is not None
        assert len(store.excluded_units()) == 300
    finally:
        store.close()


def test_results_and_segment_by(demo_db, capsys):
    path, experiment_id = demo_db
    main(["results", experiment_id, "--db", path, "--segment-by", "platform"])
    out = capsys.readouterr().out
    assert "by platform" in out
    assert "decision:" in out


def test_ramp_command(db, capsys):
    from tangle.core.models import (
        Experiment,
        ExperimentStatus,
        MetricKind,
        MetricSpec,
        Variant,
    )

    store = Store(db)
    exp = store.create_experiment(
        Experiment(
            name="e",
            hypothesis="h",
            layer="l",
            traffic=0.05,
            variants=[
                Variant(key="control", weight=1, is_control=True),
                Variant(key="treatment", weight=1),
            ],
            metrics=[MetricSpec(name="m", kind=MetricKind.CONVERSION)],
        )
    )
    store.set_experiment_status(exp.id, ExperimentStatus.RUNNING)
    store.close()

    main(["ramp", exp.id, "0.5", "--db", db])
    assert "50.00%" in capsys.readouterr().out

    # Ramping down is refused with a message, not a traceback.
    with pytest.raises(SystemExit) as exit_info:
        main(["ramp", exp.id, "0.1", "--db", db])
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "error:" in err and "down" in err


def test_exclude_and_audit_commands(demo_db, capsys):
    path, experiment_id = demo_db
    main(["exclude", "user_7", "--reason", "internal QA", "--db", path])
    assert "excluded user_7" in capsys.readouterr().out

    main(["audit", experiment_id, "--db", path, "--limit", "5"])
    audit_out = capsys.readouterr().out
    assert "ramped" in audit_out
    assert "created" in audit_out


def test_results_for_a_missing_experiment_fails_cleanly(db, capsys):
    Store(db).close()
    with pytest.raises(SystemExit) as exit_info:
        main(["results", "exp_missing", "--db", db])
    assert exit_info.value.code == 1
    assert "not found" in capsys.readouterr().err
