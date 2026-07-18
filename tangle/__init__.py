"""Tangle: an end-to-end ML experimentation platform.

Components:
    - tangle.core        domain models (experiments, variants, events, runs)
    - tangle.assignment  deterministic hash-based bucketing with layers
    - tangle.stats       frequentist + sequential statistics, SRM, CUPED
    - tangle.storage     SQLite-backed event and config store
    - tangle.tracking    ML run tracking (params / metrics / artifacts)
    - tangle.api         FastAPI service
    - tangle.cli         command-line interface
"""

__version__ = "0.1.0"
