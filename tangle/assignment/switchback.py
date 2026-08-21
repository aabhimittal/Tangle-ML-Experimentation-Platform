"""Switchback (time-randomized) experiments.

User-level randomization assumes one unit's treatment does not affect
another's outcome. In a marketplace that assumption is simply false:
change a pricing or dispatch policy for half the riders and the other
half feel it through the same pool of drivers. Both arms move, the
measured difference shrinks toward zero, and the experiment reports "no
effect" for a change that had one.

The standard answer is to randomize *time* instead of users: the whole
system runs treatment for an interval, then control, then treatment,
switching on a fixed cadence. Everyone in an interval gets the same
policy, so within-interval interference is no longer confounding.

Two details decide whether the analysis is honest:

**Carryover.** The effects of the previous interval bleed into the start
of the next one — drivers repositioned under treatment are still
repositioned a minute later. A burn-in window at the head of each
interval is dropped from analysis.

**The unit of analysis is the interval, not the event.** This is the
error that makes switchback results look far stronger than they are. A
6-hour test at 30-minute intervals has twelve independent observations,
not the 400,000 orders that occurred during them. Treating orders as
independent understates the variance by orders of magnitude.
`aggregate_intervals` collapses events to one value per interval so the
downstream t-test sees the twelve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tangle.assignment.bucketing import choose_variant, unit_hash
from tangle.exceptions import ValidationError


@dataclass
class SwitchbackConfig:
    """Cadence for a time-randomized experiment."""

    interval_seconds: float
    # Leading slice of each interval discarded from analysis, absorbing
    # carryover from the previous interval's policy.
    burn_in_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.interval_seconds <= 0:
            raise ValidationError("interval_seconds must be > 0")
        if self.burn_in_seconds < 0:
            raise ValidationError("burn_in_seconds must be >= 0")
        if self.burn_in_seconds >= self.interval_seconds:
            raise ValidationError(
                "burn_in_seconds must be shorter than interval_seconds, "
                "otherwise every event is discarded"
            )

    @property
    def usable_fraction(self) -> float:
        """Share of wall-clock time that survives burn-in."""
        return 1.0 - self.burn_in_seconds / self.interval_seconds


def interval_index(config: SwitchbackConfig, start_time: float, timestamp: float) -> int:
    """Which interval a timestamp falls in, counting from the start.

    Intervals are half-open [start + k*T, start + (k+1)*T), so a
    timestamp exactly on a boundary belongs to the interval it opens.
    """
    if timestamp < start_time:
        raise ValidationError("timestamp precedes the experiment start")
    return int(math.floor((timestamp - start_time) / config.interval_seconds))


def interval_variant(
    salt: str, index: int, weights: dict[str, float]
) -> str:
    """Deterministic policy for one interval.

    Hashing the interval index (rather than drawing at switch time) means
    any server, and any later re-analysis, reconstructs the same schedule
    from the experiment config alone.
    """
    return choose_variant(unit_hash(salt, f"switchback:{index}"), weights)


def in_burn_in(
    config: SwitchbackConfig, start_time: float, timestamp: float
) -> bool:
    """Is this timestamp inside an interval's discarded head?"""
    if config.burn_in_seconds == 0:
        return False
    offset = (timestamp - start_time) % config.interval_seconds
    return offset < config.burn_in_seconds


def schedule(
    salt: str,
    weights: dict[str, float],
    config: SwitchbackConfig,
    start_time: float,
    end_time: float,
) -> list[tuple[int, float, float, str]]:
    """The full (index, start, end, variant) plan for a time range.

    Useful for previewing an experiment before it runs and for
    reconstructing what ran after the fact.
    """
    if end_time < start_time:
        raise ValidationError("end_time must not precede start_time")
    out = []
    last = interval_index(config, start_time, max(start_time, end_time))
    for index in range(last + 1):
        opens = start_time + index * config.interval_seconds
        closes = opens + config.interval_seconds
        out.append((index, opens, closes, interval_variant(salt, index, weights)))
    return out


@dataclass
class IntervalObservation:
    """One interval's worth of data — a single analysis observation."""

    index: int
    variant: str
    value: float  # the interval's aggregate (mean by default)
    events: int


def aggregate_intervals(
    salt: str,
    weights: dict[str, float],
    config: SwitchbackConfig,
    start_time: float,
    events: list[tuple[float, float]],
    aggregate: str = "mean",
) -> list[IntervalObservation]:
    """Collapse (timestamp, value) events into one observation per interval.

    Burn-in events are dropped. Intervals that end up empty are dropped
    too — an interval with no events carries no information about the
    metric, and imputing a zero would bias whichever arm happened to run
    during a quiet stretch.
    """
    if aggregate not in {"mean", "sum", "count"}:
        raise ValidationError(f"unknown aggregate '{aggregate}'")

    buckets: dict[int, list[float]] = {}
    for timestamp, value in events:
        if timestamp < start_time:
            continue
        if in_burn_in(config, start_time, timestamp):
            continue
        buckets.setdefault(interval_index(config, start_time, timestamp), []).append(
            value
        )

    observations = []
    for index in sorted(buckets):
        values = buckets[index]
        if aggregate == "mean":
            value = sum(values) / len(values)
        elif aggregate == "sum":
            value = sum(values)
        else:
            value = float(len(values))
        observations.append(
            IntervalObservation(
                index=index,
                variant=interval_variant(salt, index, weights),
                value=value,
                events=len(values),
            )
        )
    return observations


def split_by_variant(
    observations: list[IntervalObservation],
) -> dict[str, list[float]]:
    """Group interval observations into per-variant samples, ready for a
    Welch test whose n is the number of intervals."""
    out: dict[str, list[float]] = {}
    for observation in observations:
        out.setdefault(observation.variant, []).append(observation.value)
    return out
