"""Switchback randomization and interval-level analysis."""

import random

import pytest

from tangle.assignment.switchback import (
    SwitchbackConfig,
    aggregate_intervals,
    in_burn_in,
    interval_index,
    interval_variant,
    schedule,
    split_by_variant,
)
from tangle.exceptions import ValidationError
from tangle.stats.frequentist import welch_ttest

WEIGHTS = {"control": 0.5, "treatment": 0.5}
START = 1_700_000_000.0


def test_interval_boundaries_are_half_open():
    config = SwitchbackConfig(interval_seconds=1800)
    assert interval_index(config, START, START) == 0
    assert interval_index(config, START, START + 1799.999) == 0
    assert interval_index(config, START, START + 1800) == 1
    assert interval_index(config, START, START + 3600) == 2


def test_timestamp_before_start_is_rejected():
    config = SwitchbackConfig(interval_seconds=60)
    with pytest.raises(ValidationError, match="precedes"):
        interval_index(config, START, START - 1)


def test_schedule_is_deterministic_and_reproducible():
    """Any server, and any later re-analysis, must reconstruct the same
    schedule from the config alone."""
    config = SwitchbackConfig(interval_seconds=600)
    first = schedule("salt-a", WEIGHTS, config, START, START + 3600)
    second = schedule("salt-a", WEIGHTS, config, START, START + 3600)
    assert first == second
    assert [row[0] for row in first] == list(range(7))
    assert all(row[3] in WEIGHTS for row in first)


def test_different_salts_give_different_schedules():
    config = SwitchbackConfig(interval_seconds=600)
    a = [row[3] for row in schedule("salt-a", WEIGHTS, config, START, START + 36000)]
    b = [row[3] for row in schedule("salt-b", WEIGHTS, config, START, START + 36000)]
    assert a != b


def test_schedule_split_is_balanced_over_many_intervals():
    config = SwitchbackConfig(interval_seconds=60)
    variants = [
        interval_variant("salt", i, WEIGHTS) for i in range(4000)
    ]
    treatment_share = variants.count("treatment") / len(variants)
    assert 0.45 < treatment_share < 0.55


def test_weighted_schedule_respects_weights():
    weights = {"control": 0.8, "treatment": 0.2}
    variants = [interval_variant("s", i, weights) for i in range(5000)]
    assert 0.17 < variants.count("treatment") / len(variants) < 0.23


def test_burn_in_marks_the_head_of_every_interval():
    config = SwitchbackConfig(interval_seconds=600, burn_in_seconds=60)
    assert in_burn_in(config, START, START)
    assert in_burn_in(config, START, START + 59)
    assert not in_burn_in(config, START, START + 60)
    assert not in_burn_in(config, START, START + 599)
    # ... and again at the start of the next interval.
    assert in_burn_in(config, START, START + 600)
    assert in_burn_in(config, START, START + 630)
    assert not in_burn_in(config, START, START + 700)


def test_zero_burn_in_discards_nothing():
    config = SwitchbackConfig(interval_seconds=600)
    assert config.usable_fraction == 1.0
    assert not in_burn_in(config, START, START)


def test_config_validation():
    with pytest.raises(ValidationError, match="interval_seconds"):
        SwitchbackConfig(interval_seconds=0)
    with pytest.raises(ValidationError, match="burn_in_seconds must be >= 0"):
        SwitchbackConfig(interval_seconds=60, burn_in_seconds=-1)
    with pytest.raises(ValidationError, match="every event is discarded"):
        SwitchbackConfig(interval_seconds=60, burn_in_seconds=60)


def test_aggregation_drops_burn_in_events():
    config = SwitchbackConfig(interval_seconds=100, burn_in_seconds=20)
    events = [
        (START + 5, 1000.0),  # burn-in, dropped
        (START + 50, 10.0),
        (START + 90, 20.0),
        (START + 105, 5000.0),  # burn-in of interval 1, dropped
        (START + 150, 30.0),
    ]
    observations = aggregate_intervals("s", WEIGHTS, config, START, events)
    by_index = {o.index: o for o in observations}
    assert by_index[0].value == pytest.approx(15.0)
    assert by_index[0].events == 2
    assert by_index[1].value == pytest.approx(30.0)
    assert by_index[1].events == 1


def test_empty_intervals_are_dropped_rather_than_zero_filled():
    """A quiet interval carries no information; imputing zero would
    penalize whichever policy happened to run overnight."""
    config = SwitchbackConfig(interval_seconds=100)
    events = [(START + 10, 5.0), (START + 250, 7.0)]
    observations = aggregate_intervals("s", WEIGHTS, config, START, events)
    assert [o.index for o in observations] == [0, 2]


def test_aggregate_modes():
    config = SwitchbackConfig(interval_seconds=100)
    events = [(START + 1, 2.0), (START + 2, 4.0)]
    for mode, expected in [("mean", 3.0), ("sum", 6.0), ("count", 2.0)]:
        observations = aggregate_intervals(
            "s", WEIGHTS, config, START, events, aggregate=mode
        )
        assert observations[0].value == pytest.approx(expected)
    with pytest.raises(ValidationError, match="unknown aggregate"):
        aggregate_intervals("s", WEIGHTS, config, START, events, aggregate="median")


def test_events_before_start_are_ignored():
    config = SwitchbackConfig(interval_seconds=100)
    events = [(START - 500, 99.0), (START + 10, 1.0)]
    observations = aggregate_intervals("s", WEIGHTS, config, START, events)
    assert len(observations) == 1
    assert observations[0].events == 1


def test_interval_level_analysis_is_far_less_confident_than_event_level():
    """The switchback trap, demonstrated.

    Twelve intervals of 30 minutes, no true effect, but ~500 orders per
    interval sharing an interval-level shock. Treating orders as
    independent observations produces a spurious significant result;
    aggregating to twelve interval means does not.
    """
    rng = random.Random(31)
    config = SwitchbackConfig(interval_seconds=1800)
    events: list[tuple[float, float]] = []
    for index in range(12):
        # A shock common to everything happening in this interval — the
        # correlation that event-level analysis pretends does not exist.
        interval_shock = rng.gauss(0, 3.0)
        for order in range(500):
            timestamp = START + index * 1800 + (order % 1700) + 1
            events.append((timestamp, rng.gauss(20.0 + interval_shock, 1.0)))

    observations = aggregate_intervals("salt-x", WEIGHTS, config, START, events)
    assert len(observations) == 12

    interval_samples = split_by_variant(observations)
    interval_test = welch_ttest(
        interval_samples["control"], interval_samples["treatment"]
    )

    event_samples: dict[str, list[float]] = {}
    for timestamp, value in events:
        variant = interval_variant(
            "salt-x", interval_index(config, START, timestamp), WEIGHTS
        )
        event_samples.setdefault(variant, []).append(value)
    event_test = welch_ttest(event_samples["control"], event_samples["treatment"])

    # Same underlying data, no true effect: the event-level test is
    # wildly overconfident relative to the honest interval-level one.
    assert event_test.p_value < interval_test.p_value
    assert (interval_test.ci_high - interval_test.ci_low) > 5 * (
        event_test.ci_high - event_test.ci_low
    )


def test_switchback_recovers_a_real_effect():
    rng = random.Random(5)
    config = SwitchbackConfig(interval_seconds=600, burn_in_seconds=60)
    events = []
    for index in range(120):
        variant = interval_variant("salt-y", index, WEIGHTS)
        level = 100.0 + (8.0 if variant == "treatment" else 0.0)
        for offset in range(70, 600, 10):
            events.append(
                (START + index * 600 + offset, rng.gauss(level, 4.0))
            )
    samples = split_by_variant(
        aggregate_intervals("salt-y", WEIGHTS, config, START, events)
    )
    result = welch_ttest(samples["control"], samples["treatment"])
    assert result.significant
    assert result.estimate == pytest.approx(8.0, abs=1.5)
