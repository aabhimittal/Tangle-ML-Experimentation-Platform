"""Deterministic hash-based assignment.

A unit's assignment is a pure function of (layer, experiment salt, unit id):
no randomness is stored, every server computes the same answer, and
re-serving a returning unit is free. Two independent hashes are used:

    layer_bucket(layer, unit)          -> position in the layer's [0, 1)
                                          bucket space; experiments in the
                                          same layer own disjoint slices, so
                                          they are mutually exclusive.
    unit_hash(experiment.salt, unit)   -> variant choice within the
                                          experiment.

Using separate hashes (different domain-separation prefixes) keeps layer
inclusion and variant choice statistically independent — otherwise units at
the low end of an experiment's slice would systematically land in the first
variant.
"""

from __future__ import annotations

import hashlib

from tangle.core.models import Experiment

# 60 bits of hash gives ~1e-18 resolution; float64 holds it exactly.
_PRECISION = 2**60


def _uniform(key: str) -> float:
    """Map an arbitrary string to a uniform float in [0, 1)."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") >> 4) / _PRECISION


def layer_bucket(layer: str, unit_id: str) -> float:
    """Position of a unit in a layer's bucket space, in [0, 1)."""
    return _uniform(f"tangle:layer:{layer}:{unit_id}")


def unit_hash(salt: str, unit_id: str) -> float:
    """Per-experiment uniform draw used for variant selection, in [0, 1)."""
    return _uniform(f"tangle:variant:{salt}:{unit_id}")


def choose_variant(draw: float, weights: dict[str, float]) -> str:
    """Pick a variant from a uniform draw and normalized weights.

    Shared by unit assignment, switchback intervals, and bandit
    allocation so all three inherit the same boundary handling.
    """
    if not weights:
        raise ValueError("cannot choose a variant from an empty weight map")
    cumulative = 0.0
    for key, weight in weights.items():
        cumulative += weight
        if draw < cumulative:
            return key
    # Guard against float round-off on the last boundary.
    return list(weights)[-1]


def assign(experiment: Experiment, unit_id: str) -> str | None:
    """Return the variant key for a unit, or None if the unit is not in the
    experiment (outside its layer slice).

    Pure and deterministic: safe to call anywhere, any number of times.
    """
    position = layer_bucket(experiment.layer, unit_id)
    if not (experiment.bucket_start <= position < experiment.bucket_end):
        return None
    return choose_variant(
        unit_hash(experiment.salt, unit_id), experiment.variant_weights()
    )
