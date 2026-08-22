"""API coverage for targeting, ramping, exclusions, segments, planning."""

import pytest
from fastapi.testclient import TestClient

from tangle.api.app import create_app
from tangle.storage.db import Store


@pytest.fixture
def client():
    store = Store()
    with TestClient(create_app(store)) as c:
        c.store = store
        yield c
    store.close()


def _payload(**overrides):
    body = {
        "name": "exp",
        "hypothesis": "h",
        "layer": "default",
        "traffic": 1.0,
        "variants": [
            {"key": "control", "weight": 1, "is_control": True},
            {"key": "treatment", "weight": 1},
        ],
        "metrics": [{"name": "purchase", "kind": "conversion"}],
    }
    body.update(overrides)
    return body


# ------------------------------ targeting ------------------------------


def test_targeting_filters_assignment_without_logging_exposure(client):
    """An ineligible unit must not appear in the denominator."""
    rule = {
        "op": "and",
        "rules": [
            {"op": "eq", "attribute": "country", "value": "CA"},
            {"op": "gte", "attribute": "age", "value": 18},
        ],
    }
    exp = client.post("/experiments", json=_payload(targeting=rule)).json()
    assert exp["targeting"] == rule
    assert "country == 'CA'" in exp["targeting_description"]
    client.post(f"/experiments/{exp['id']}/start")

    eligible = client.post(
        f"/experiments/{exp['id']}/assignment",
        json={"unit_id": "u1", "attributes": {"country": "CA", "age": 30}},
    ).json()
    assert eligible["eligible"] and eligible["exposed"]

    for attributes in (
        {"country": "US", "age": 30},
        {"country": "CA", "age": 12},
        {},  # no context at all
    ):
        result = client.post(
            f"/experiments/{exp['id']}/assignment",
            json={"unit_id": "u2", "attributes": attributes},
        ).json()
        assert not result["eligible"]
        assert not result["exposed"]
        assert result["variant"] is None

    report = client.get(f"/experiments/{exp['id']}/results").json()
    assert sum(report["exposures"].values()) == 1


def test_targeting_attributes_are_persisted_for_segmentation(client):
    exp = client.post("/experiments", json=_payload()).json()
    client.post(f"/experiments/{exp['id']}/start")
    client.post(
        f"/experiments/{exp['id']}/assignment",
        json={"unit_id": "u1", "attributes": {"country": "CA", "age": 30}},
    )
    assert client.store.get_unit_attributes("u1") == {"country": "CA", "age": 30}


def test_get_assignment_still_works_without_targeting(client):
    exp = client.post("/experiments", json=_payload()).json()
    client.post(f"/experiments/{exp['id']}/start")
    result = client.get(
        f"/experiments/{exp['id']}/assignment", params={"unit_id": "u1"}
    ).json()
    assert result["eligible"] and result["exposed"]


def test_invalid_targeting_is_rejected_at_creation(client):
    bad = _payload(targeting={"op": "regex", "attribute": "a", "value": "x"})
    response = client.post("/experiments", json=bad)
    assert response.status_code == 422
    assert "unknown targeting operator" in response.json()["detail"]


# ------------------------------- ramping -------------------------------


def test_ramp_endpoint(client):
    exp = client.post("/experiments", json=_payload(traffic=0.05)).json()
    client.post(f"/experiments/{exp['id']}/start")

    ramped = client.post(
        f"/experiments/{exp['id']}/ramp", json={"traffic": 0.5, "actor": "alice"}
    )
    assert ramped.status_code == 200
    body = ramped.json()
    assert body["traffic"] == pytest.approx(0.5)
    assert body["bucket_start"] == exp["bucket_start"]

    audit = client.get(f"/experiments/{exp['id']}/audit").json()
    assert audit[0]["action"] == "ramped"
    assert audit[0]["actor"] == "alice"


def test_ramping_down_is_rejected(client):
    exp = client.post("/experiments", json=_payload(traffic=0.5)).json()
    response = client.post(f"/experiments/{exp['id']}/ramp", json={"traffic": 0.1})
    assert response.status_code == 422
    assert "down" in response.json()["detail"]


def test_ramp_into_a_neighbour_is_a_conflict(client):
    first = client.post(
        "/experiments", json=_payload(name="a", layer="L", traffic=0.2)
    ).json()
    client.post("/experiments", json=_payload(name="b", layer="L", traffic=0.2))
    response = client.post(f"/experiments/{first['id']}/ramp", json={"traffic": 0.9})
    assert response.status_code == 409


def test_audit_of_unknown_experiment_is_404(client):
    assert client.get("/experiments/exp_nope/audit").status_code == 404


# ------------------------------ exclusions -----------------------------


def test_exclusion_endpoints_change_the_report(client):
    exp = client.post("/experiments", json=_payload()).json()
    client.post(f"/experiments/{exp['id']}/start")
    for i in range(200):
        client.get(
            f"/experiments/{exp['id']}/assignment", params={"unit_id": f"u{i}"}
        )
    before = client.get(f"/experiments/{exp['id']}/results").json()
    total_before = sum(before["exposures"].values())

    assert (
        client.post("/units/u0/exclude", json={"reason": "bot"}).status_code == 204
    )
    listed = client.get("/units/excluded").json()
    assert listed == [{"unit_id": "u0", "reason": "bot"}]

    after = client.get(f"/experiments/{exp['id']}/results").json()
    assert sum(after["exposures"].values()) == total_before - 1
    assert after["excluded_units"] == 1

    assert client.delete("/units/u0/exclude").json() == {"was_excluded": True}
    assert client.delete("/units/u0/exclude").json() == {"was_excluded": False}
    restored = client.get(f"/experiments/{exp['id']}/results").json()
    assert sum(restored["exposures"].values()) == total_before


# ---------------------------- rich reporting ---------------------------


def test_report_exposes_guardrails_and_decision(client):
    exp = client.post(
        "/experiments",
        json=_payload(
            metrics=[
                {"name": "purchase", "kind": "conversion"},
                {
                    "name": "latency",
                    "kind": "continuous",
                    "is_guardrail": True,
                    "guardrail_margin": 0.01,
                    "higher_is_better": False,
                },
            ]
        ),
    ).json()
    client.post(f"/experiments/{exp['id']}/start")

    import random

    rng = random.Random(3)
    events = []
    for i in range(3000):
        assignment = client.get(
            f"/experiments/{exp['id']}/assignment", params={"unit_id": f"u{i}"}
        ).json()
        variant = assignment["variant"]
        if rng.random() < (0.20 if variant == "treatment" else 0.10):
            events.append({"unit_id": f"u{i}", "metric": "purchase", "value": 1.0})
        latency = 100.0 + (20.0 if variant == "treatment" else 0.0)
        events.append(
            {
                "unit_id": f"u{i}",
                "metric": "latency",
                "value": rng.gauss(latency, 5.0),
            }
        )
    client.post("/events", json={"events": events})

    report = client.get(f"/experiments/{exp['id']}/results").json()
    guardrail = report["guardrails"][0]
    assert guardrail["metric"] == "latency"
    assert guardrail["verdict"] == "fail"
    assert guardrail["blocks_launch"]
    assert report["decision"]["verdict"] == "do_not_ship"
    assert "breached" in report["decision"]["reasons"][0]

    comparison = report["comparisons"][0]
    assert comparison["bayes"]["prob_treatment_better"] > 0.99
    assert comparison["mde_relative"] is not None
    assert comparison["conclusive"]


def test_report_segments_by_a_stored_attribute(client):
    exp = client.post("/experiments", json=_payload()).json()
    client.post(f"/experiments/{exp['id']}/start")

    import random

    rng = random.Random(5)
    events = []
    for i in range(2000):
        platform = "ios" if i % 2 else "android"
        assignment = client.post(
            f"/experiments/{exp['id']}/assignment",
            json={"unit_id": f"u{i}", "attributes": {"platform": platform}},
        ).json()
        rate = 0.13 if assignment["variant"] == "treatment" else 0.10
        if rng.random() < rate:
            events.append({"unit_id": f"u{i}", "metric": "purchase", "value": 1.0})
    client.post("/events", json={"events": events})

    report = client.get(
        f"/experiments/{exp['id']}/results", params={"segment_by": "platform"}
    ).json()
    assert len(report["segments"]) == 1
    analysis = report["segments"][0]
    assert analysis["attribute"] == "platform"
    assert {s["value"] for s in analysis["segments"]} == {"ios", "android"}


def test_api_rejects_non_finite_and_empty_events(client):
    """A JSON client can send Infinity; SQLite would store NaN as NULL and
    lose it silently, so the boundary rejects it."""
    # NaN and Infinity are not valid JSON, but plenty of encoders emit
    # them anyway, so they arrive as raw literals rather than via json=.
    for literal in ("NaN", "Infinity", "-Infinity"):
        response = client.post(
            "/events",
            content=(
                '{"events": [{"unit_id": "u1", "metric": "rev", '
                f'"value": {literal}}}]}}'
            ),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
    assert (
        client.post(
            "/events", json={"events": [{"unit_id": "", "metric": "rev", "value": 1.0}]}
        ).status_code
        == 422
    )


def test_event_idempotency_over_the_api(client):
    events = [
        {"unit_id": "u1", "metric": "revenue", "value": 10.0, "event_key": "o1"},
        {"unit_id": "u1", "metric": "revenue", "value": 20.0, "event_key": "o2"},
    ]
    first = client.post("/events", json={"events": events}).json()
    assert first == {"accepted": 2, "duplicates": 0, "submitted": 2}

    second = client.post("/events", json={"events": events}).json()
    assert second == {"accepted": 0, "duplicates": 2, "submitted": 2}
    assert client.store.unit_metric_totals("revenue", ["u1"]) == {"u1": 30.0}


# ------------------------------- planning ------------------------------


def test_sample_size_endpoint(client):
    response = client.post(
        "/power/sample-size",
        json={"baseline_rate": 0.10, "relative_effect": 0.05},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["n_control"] == pytest.approx(57764, rel=0.01)
    assert body["total"] == body["n_control"] + body["n_treatment"]
    assert body["absolute_effect"] == pytest.approx(0.005)


def test_sample_size_rejects_impossible_plans(client):
    assert (
        client.post(
            "/power/sample-size",
            json={"baseline_rate": 0.6, "relative_effect": 2.0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/power/sample-size",
            json={"baseline_rate": 0.1, "relative_effect": 0.0},
        ).status_code
        == 422
    )


def test_bandit_allocation_endpoint(client):
    response = client.post(
        "/bandit/allocation",
        json={
            "arms": {
                "a": {"successes": 100, "trials": 1000},
                "b": {"successes": 160, "trials": 1000},
            },
            "seed": 7,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["best_arm"] == "b"
    assert body["weights"]["b"] > body["weights"]["a"]
    assert sum(body["weights"].values()) == pytest.approx(1.0)
    assert body["weights"]["a"] >= body["floor"]


def test_bandit_allocation_rejects_an_impossible_floor(client):
    response = client.post(
        "/bandit/allocation",
        json={
            "arms": {f"v{i}": {"successes": 1, "trials": 10} for i in range(5)},
            "floor": 0.25,
        },
    )
    assert response.status_code == 422
