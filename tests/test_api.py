"""End-to-end API test: create -> start -> assign -> events -> results,
plus run tracking and error mapping."""

import random

import pytest
from fastapi.testclient import TestClient

from tangle.api.app import create_app
from tangle.storage.db import Store


@pytest.fixture
def client():
    store = Store()
    with TestClient(create_app(store)) as c:
        yield c
    store.close()


EXPERIMENT = {
    "name": "checkout-copy",
    "hypothesis": "New CTA copy lifts conversion",
    "layer": "checkout",
    "traffic": 1.0,
    "variants": [
        {"key": "control", "weight": 1, "is_control": True},
        {"key": "treatment", "weight": 1},
    ],
    "metrics": [{"name": "purchase", "kind": "conversion"}],
}


def test_full_experiment_flow(client):
    r = client.post("/experiments", json=EXPERIMENT)
    assert r.status_code == 201
    exp = r.json()

    # Assignment refused while draft.
    r = client.get(
        f"/experiments/{exp['id']}/assignment", params={"unit_id": "u1"}
    )
    assert r.status_code == 409

    assert client.post(f"/experiments/{exp['id']}/start").status_code == 200

    # Simulate traffic with a real effect.
    rng = random.Random(9)
    events = []
    for i in range(3000):
        uid = f"user{i}"
        a = client.get(
            f"/experiments/{exp['id']}/assignment", params={"unit_id": uid}
        ).json()
        assert a["exposed"] and a["variant"] in {"control", "treatment"}
        # Deterministic: same unit, same answer.
        again = client.get(
            f"/experiments/{exp['id']}/assignment", params={"unit_id": uid}
        ).json()
        assert again["variant"] == a["variant"]
        # The experiment's salt is a random UUID, so which units land in
        # which arm differs every run. The effect is sized well clear of
        # the significance boundary so the assertion below does not
        # depend on that draw.
        cr = 0.20 if a["variant"] == "treatment" else 0.10
        if rng.random() < cr:
            events.append({"unit_id": uid, "metric": "purchase", "value": 1.0})
    r = client.post("/events", json={"events": events})
    assert r.status_code == 202 and r.json()["accepted"] == len(events)

    report = client.get(f"/experiments/{exp['id']}/results").json()
    assert report["trustworthy"]
    assert not report["srm"]["mismatch"]
    assert sum(report["exposures"].values()) == 3000
    (comparison,) = report["comparisons"]
    assert comparison["metric"] == "purchase"
    assert comparison["treatment_mean"] > comparison["control_mean"]
    assert comparison["fixed_horizon"]["significant"]

    assert client.post(f"/experiments/{exp['id']}/stop").status_code == 200


def test_error_mapping(client):
    assert client.get("/experiments/exp_missing").status_code == 404
    bad = dict(EXPERIMENT, name="bad", variants=EXPERIMENT["variants"][:1])
    assert client.post("/experiments", json=bad).status_code == 422
    # Layer capacity conflict -> 409
    client.post("/experiments", json=EXPERIMENT)
    clash = dict(EXPERIMENT, name="second-full-traffic")
    assert client.post("/experiments", json=clash).status_code == 409


def test_run_endpoints(client):
    run = client.post(
        "/runs", json={"name": "train", "params": {"lr": "0.01"}}
    ).json()
    client.post(f"/runs/{run['id']}/metrics", json={"name": "auc", "value": 0.8})
    client.post(
        f"/runs/{run['id']}/artifacts", json={"name": "model", "uri": "s3://m"}
    )
    finished = client.post(f"/runs/{run['id']}/finish").json()
    assert finished["status"] == "finished"
    assert finished["metrics"]["auc"] == [[0, 0.8]]
    # Logging to a finished run -> 409
    r = client.post(f"/runs/{run['id']}/metrics", json={"name": "auc", "value": 0.9})
    assert r.status_code == 409
    runs = client.get("/runs").json()
    assert len(runs) == 1


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
