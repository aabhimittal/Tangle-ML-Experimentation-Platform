"""Thompson-sampling allocation for regret-sensitive experiments.

A fixed 50/50 split is the right design when the goal is a precise
estimate of the effect. It is the wrong design when the goal is to lose
as little as possible while finding the winner — a three-day promotional
campaign, a push-notification headline, a set of homepage creatives.
There, half the traffic spent on a variant that is already visibly losing
is pure cost, and the experiment ends before anyone reads the report.

Thompson sampling allocates traffic in proportion to each arm's
posterior probability of being best: strong arms get more traffic,
weak arms get less, and the split keeps adapting as evidence arrives.

Two things make this safe to run inside an experimentation platform
rather than as a black box next to one:

**Allocation is a snapshot, and assignment stays a pure hash.** The
bandit does not decide per request. It periodically computes a weight
map, which is then fed to the same deterministic bucketing used by fixed
experiments. A returning unit keeps its variant, the assignment is
reproducible from stored config, and the exposure log stays meaningful.

**Every arm keeps a floor.** Unconstrained Thompson sampling can drive an
arm to near-zero traffic on an unlucky early streak and never revisit it,
which both risks locking in the wrong winner and leaves the arm with too
few samples to analyze afterwards. A floor (5% by default) bounds the
worst case and keeps the final read-out interpretable.

Note that adaptively-allocated data breaks the fixed-horizon tests in
`stats.frequentist`: the sample sizes are outcome-dependent, so the usual
p-values do not apply. Bandits are for choosing, not for measuring.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from tangle.core.models import now
from tangle.exceptions import ValidationError

DEFAULT_FLOOR = 0.05
DEFAULT_DRAWS = 2000


@dataclass
class ArmStats:
    """Observed performance of one variant."""

    successes: int
    trials: int

    def __post_init__(self) -> None:
        if self.trials < 0 or self.successes < 0:
            raise ValidationError("arm counts must be >= 0")
        if self.successes > self.trials:
            raise ValidationError("successes cannot exceed trials")

    @property
    def rate(self) -> float:
        return self.successes / self.trials if self.trials else 0.0


@dataclass
class BanditAllocation:
    """A traffic split, valid until the next recomputation."""

    weights: dict[str, float]
    draws: int
    floor: float
    computed_at: float = field(default_factory=now)

    def best_arm(self) -> str:
        return max(self.weights, key=lambda k: self.weights[k])


def thompson_allocation(
    arms: dict[str, ArmStats],
    floor: float = DEFAULT_FLOOR,
    draws: int = DEFAULT_DRAWS,
    seed: int | None = None,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> BanditAllocation:
    """Traffic weights proportional to P(arm is best), with a floor.

    `seed` makes the result reproducible: the same posteriors and seed
    always produce the same split, so an allocation can be recomputed
    from stored counts and audited after the fact.
    """
    if not arms:
        raise ValidationError("need at least one arm")
    if len(arms) < 2:
        raise ValidationError("bandit allocation needs at least 2 arms")
    if draws < 1:
        raise ValidationError("draws must be >= 1")
    if floor < 0:
        raise ValidationError("floor must be >= 0")
    if floor * len(arms) > 1.0:
        raise ValidationError(
            f"a floor of {floor} across {len(arms)} arms exceeds all traffic"
        )

    keys = sorted(arms)
    rng = random.Random(seed)
    wins = {key: 0 for key in keys}
    for _ in range(draws):
        best_key, best_sample = None, -1.0
        for key in keys:
            stats = arms[key]
            sample = rng.betavariate(
                stats.successes + prior_alpha,
                stats.trials - stats.successes + prior_beta,
            )
            if sample > best_sample:
                best_key, best_sample = key, sample
        wins[best_key] += 1

    raw = {key: wins[key] / draws for key in keys}
    # Mix each arm toward the floor: w' = floor + (1 - k*floor) * w keeps
    # the weights summing to 1 while guaranteeing every arm its minimum.
    headroom = 1.0 - floor * len(keys)
    weights = {key: floor + headroom * value for key, value in raw.items()}
    return BanditAllocation(weights=weights, draws=draws, floor=floor)


def uniform_allocation(
    variant_keys: list[str], floor: float = DEFAULT_FLOOR
) -> BanditAllocation:
    """Cold-start split, before any arm has data."""
    if len(variant_keys) < 2:
        raise ValidationError("need at least 2 variants")
    share = 1.0 / len(variant_keys)
    return BanditAllocation(
        weights={key: share for key in variant_keys}, draws=0, floor=floor
    )


def regret(arms: dict[str, ArmStats]) -> float:
    """Successes forgone by not having played the best arm throughout.

    The number that justifies running a bandit at all: it is what the
    fixed split cost, in the metric's own units.
    """
    if not arms:
        return 0.0
    total_trials = sum(a.trials for a in arms.values())
    if total_trials == 0:
        return 0.0
    best_rate = max(a.rate for a in arms.values())
    observed = sum(a.successes for a in arms.values())
    return best_rate * total_trials - observed
