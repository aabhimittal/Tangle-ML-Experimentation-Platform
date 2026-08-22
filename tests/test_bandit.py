"""Thompson-sampling allocation."""

import pytest

from tangle.assignment.bandit import (
    ArmStats,
    regret,
    thompson_allocation,
    uniform_allocation,
)
from tangle.assignment.bucketing import choose_variant, unit_hash
from tangle.exceptions import ValidationError


def test_weights_are_a_distribution():
    allocation = thompson_allocation(
        {"a": ArmStats(50, 500), "b": ArmStats(60, 500)}, seed=1
    )
    assert sum(allocation.weights.values()) == pytest.approx(1.0)
    assert all(0.0 <= w <= 1.0 for w in allocation.weights.values())


def test_the_better_arm_gets_more_traffic():
    allocation = thompson_allocation(
        {"control": ArmStats(100, 2000), "treatment": ArmStats(160, 2000)}, seed=7
    )
    assert allocation.weights["treatment"] > allocation.weights["control"]
    assert allocation.best_arm() == "treatment"


def test_allocation_sharpens_as_evidence_accumulates():
    """Same 15% relative lift, three sample sizes: the split moves
    further from 50/50 as the posteriors separate."""
    shares = []
    for n in (100, 400, 2_000):
        allocation = thompson_allocation(
            {"a": ArmStats(int(n * 0.10), n), "b": ArmStats(int(n * 0.115), n)},
            seed=3,
        )
        shares.append(allocation.weights["b"])
    assert 0.5 < shares[0] < shares[1] < shares[2] < 0.95


def test_allocation_saturates_at_the_floor_complement():
    """Once an arm wins every posterior draw the split cannot sharpen
    further: the floor caps exploitation at 1 - floor*(k-1), which is
    the guarantee that keeps the losing arm measurable."""
    overwhelming = thompson_allocation(
        {"a": ArmStats(100, 10_000), "b": ArmStats(2_000, 10_000)},
        floor=0.05,
        seed=3,
    )
    assert overwhelming.weights["b"] == pytest.approx(0.95)
    assert overwhelming.weights["a"] == pytest.approx(0.05)


def test_cold_start_is_uniform():
    """No data means no opinion: an unplayed arm must not be starved by
    the prior."""
    allocation = thompson_allocation(
        {"a": ArmStats(0, 0), "b": ArmStats(0, 0), "c": ArmStats(0, 0)}, seed=11
    )
    for weight in allocation.weights.values():
        assert weight == pytest.approx(1 / 3, abs=0.05)


def test_an_untried_arm_keeps_meaningful_traffic():
    """A new creative added mid-campaign competes against an incumbent
    with thousands of trials; it must still get explored."""
    allocation = thompson_allocation(
        {"incumbent": ArmStats(500, 5000), "fresh": ArmStats(0, 0)}, seed=5
    )
    assert allocation.weights["fresh"] > 0.1


def test_the_floor_protects_a_losing_arm():
    """Unconstrained Thompson sampling would drive this arm to ~0 and
    leave it unanalyzable at the end of the campaign."""
    arms = {"winner": ArmStats(900, 1000), "loser": ArmStats(5, 1000)}
    allocation = thompson_allocation(arms, floor=0.05, seed=2)
    assert allocation.weights["loser"] >= 0.05
    assert allocation.weights["winner"] > 0.9


def test_zero_floor_allows_full_exploitation():
    arms = {"winner": ArmStats(900, 1000), "loser": ArmStats(5, 1000)}
    allocation = thompson_allocation(arms, floor=0.0, seed=2)
    assert allocation.weights["loser"] == pytest.approx(0.0, abs=1e-9)
    assert sum(allocation.weights.values()) == pytest.approx(1.0)


def test_floor_applies_across_many_arms():
    arms = {f"v{i}": ArmStats(i * 10, 1000) for i in range(8)}
    allocation = thompson_allocation(arms, floor=0.05, seed=4)
    assert all(w >= 0.05 - 1e-12 for w in allocation.weights.values())
    assert sum(allocation.weights.values()) == pytest.approx(1.0)


def test_impossible_floor_is_rejected():
    arms = {f"v{i}": ArmStats(1, 10) for i in range(5)}
    with pytest.raises(ValidationError, match="exceeds all traffic"):
        thompson_allocation(arms, floor=0.25)


def test_allocation_is_reproducible_from_the_same_seed():
    """An allocation has to be auditable: given the stored counts and the
    stored seed, anyone must be able to recompute the exact split that
    was served."""
    arms = {"a": ArmStats(30, 300), "b": ArmStats(45, 300), "c": ArmStats(20, 300)}
    first = thompson_allocation(arms, seed=42)
    second = thompson_allocation(arms, seed=42)
    assert first.weights == second.weights
    assert thompson_allocation(arms, seed=43).weights != first.weights


def test_allocation_does_not_depend_on_arm_insertion_order():
    forward = thompson_allocation(
        {"a": ArmStats(30, 300), "b": ArmStats(45, 300)}, seed=9
    )
    backward = thompson_allocation(
        {"b": ArmStats(45, 300), "a": ArmStats(30, 300)}, seed=9
    )
    assert forward.weights == backward.weights


def test_assignment_under_an_allocation_stays_deterministic():
    """The bandit only chooses weights; the variant a unit sees is still
    a pure hash, so a returning unit keeps its experience."""
    allocation = thompson_allocation(
        {"a": ArmStats(100, 1000), "b": ArmStats(140, 1000)}, seed=8
    )
    for unit in ("user_1", "user_77", "user_abc"):
        draws = [
            choose_variant(unit_hash("salt", unit), allocation.weights)
            for _ in range(5)
        ]
        assert len(set(draws)) == 1


def test_assignment_follows_the_allocated_split():
    allocation = thompson_allocation(
        {"a": ArmStats(100, 2000), "b": ArmStats(300, 2000)}, seed=6
    )
    units = [f"user_{i}" for i in range(20000)]
    served = [choose_variant(unit_hash("salt", u), allocation.weights) for u in units]
    observed_b = served.count("b") / len(served)
    assert observed_b == pytest.approx(allocation.weights["b"], abs=0.02)


def test_input_validation():
    with pytest.raises(ValidationError, match="at least 2 arms"):
        thompson_allocation({"a": ArmStats(1, 10)})
    with pytest.raises(ValidationError, match="at least one arm"):
        thompson_allocation({})
    with pytest.raises(ValidationError, match="draws"):
        thompson_allocation({"a": ArmStats(1, 10), "b": ArmStats(2, 10)}, draws=0)
    with pytest.raises(ValidationError, match="floor must be >= 0"):
        thompson_allocation({"a": ArmStats(1, 10), "b": ArmStats(2, 10)}, floor=-0.1)


def test_arm_stats_validation():
    with pytest.raises(ValidationError, match="cannot exceed trials"):
        ArmStats(11, 10)
    with pytest.raises(ValidationError, match=">= 0"):
        ArmStats(-1, 10)
    assert ArmStats(0, 0).rate == 0.0


def test_uniform_allocation():
    allocation = uniform_allocation(["a", "b", "c", "d"])
    assert allocation.weights == {k: 0.25 for k in "abcd"}
    assert allocation.draws == 0
    with pytest.raises(ValidationError, match="at least 2 variants"):
        uniform_allocation(["a"])


def test_regret_quantifies_what_the_split_cost():
    arms = {"good": ArmStats(300, 1000), "bad": ArmStats(100, 1000)}
    # Best rate 0.3 over 2000 trials would have yielded 600; we got 400.
    assert regret(arms) == pytest.approx(200.0)
    assert regret({}) == 0.0
    assert regret({"a": ArmStats(0, 0), "b": ArmStats(0, 0)}) == 0.0
