"""Tangle: an end-to-end ML experimentation platform.

Components:
    - tangle.core        domain models (experiments, variants, events, runs)
    - tangle.assignment  deterministic hash-based bucketing with layers,
                         targeting rules, switchback intervals, bandits
    - tangle.stats       frequentist + sequential statistics, SRM, CUPED,
                         delta-method ratios, robust/outlier handling,
                         multiple-comparison correction, power and MDE,
                         Bayesian decisions, guardrail non-inferiority
    - tangle.storage     SQLite-backed event and config store, with
                         idempotent ingestion, exclusions, and an audit log
    - tangle.tracking    ML run tracking (params / metrics / artifacts)
    - tangle.api         FastAPI service
    - tangle.cli         command-line interface
"""

__version__ = "0.1.0"
