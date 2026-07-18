"""SQLite-backed store.

Design notes:
- Raw events (exposures, metric events) are append-only; analysis always
  recomputes from them. No pre-aggregation to drift out of sync.
- Layer capacity is managed here: creating an experiment atomically
  allocates a free, disjoint slice of its layer's [0, 1) bucket space, so
  mutual exclusion is a storage invariant rather than a caller convention.
- WAL mode + a single connection per Store keeps this correct for the
  single-process service; the repository interface is the seam where a
  Postgres implementation would slot in.
"""

from __future__ import annotations

import json
import sqlite3
import threading

from tangle.core.models import (
    Experiment,
    ExperimentStatus,
    ExposureEvent,
    MetricEvent,
    MetricKind,
    MetricSpec,
    Run,
    RunStatus,
    Variant,
    now,
)
from tangle.exceptions import CapacityError, NotFoundError, StateError, ValidationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    hypothesis TEXT NOT NULL,
    layer TEXT NOT NULL,
    status TEXT NOT NULL,
    traffic REAL NOT NULL,
    bucket_start REAL NOT NULL,
    bucket_end REAL NOT NULL,
    salt TEXT NOT NULL,
    variants TEXT NOT NULL,
    metrics TEXT NOT NULL,
    created_at REAL NOT NULL,
    started_at REAL,
    stopped_at REAL
);
CREATE TABLE IF NOT EXISTS exposures (
    experiment_id TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    variant TEXT NOT NULL,
    timestamp REAL NOT NULL,
    PRIMARY KEY (experiment_id, unit_id)
);
CREATE TABLE IF NOT EXISTS metric_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metric_events_unit
    ON metric_events (metric, unit_id);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    experiment_id TEXT,
    status TEXT NOT NULL,
    params TEXT NOT NULL,
    metrics TEXT NOT NULL,
    artifacts TEXT NOT NULL,
    created_at REAL NOT NULL,
    finished_at REAL
);
"""


class Store:
    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------

    def create_experiment(self, exp: Experiment) -> Experiment:
        if not exp.variants or len(exp.variants) < 2:
            raise ValidationError("an experiment needs at least 2 variants")
        if len({v.key for v in exp.variants}) != len(exp.variants):
            raise ValidationError("variant keys must be unique")
        if any(v.weight <= 0 for v in exp.variants):
            raise ValidationError("variant weights must be > 0")
        if not (0 < exp.traffic <= 1):
            raise ValidationError("traffic must be in (0, 1]")
        if not exp.metrics:
            raise ValidationError("an experiment needs at least one metric")
        if any(
            existing.name == exp.name for existing in self.list_experiments()
        ):
            raise ValidationError(f"experiment name '{exp.name}' already exists")
        with self._lock:
            start = self._allocate_layer_slice(exp.layer, exp.traffic)
            exp.bucket_start = start
            exp.bucket_end = start + exp.traffic
            self._conn.execute(
                """INSERT INTO experiments
                   (id, name, hypothesis, layer, status, traffic,
                    bucket_start, bucket_end, salt, variants, metrics,
                    created_at, started_at, stopped_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    exp.id,
                    exp.name,
                    exp.hypothesis,
                    exp.layer,
                    exp.status.value,
                    exp.traffic,
                    exp.bucket_start,
                    exp.bucket_end,
                    exp.salt,
                    json.dumps([vars(v) for v in exp.variants]),
                    json.dumps(
                        [
                            {
                                "name": m.name,
                                "kind": m.kind.value,
                                "cuped_covariate": m.cuped_covariate,
                            }
                            for m in exp.metrics
                        ]
                    ),
                    exp.created_at,
                    exp.started_at,
                    exp.stopped_at,
                ),
            )
            self._conn.commit()
        return exp

    def _allocate_layer_slice(self, layer: str, traffic: float) -> float:
        """Find a free [start, start+traffic) interval in the layer.

        Active experiments (anything not archived) hold their slice.
        """
        rows = self._conn.execute(
            """SELECT bucket_start, bucket_end FROM experiments
               WHERE layer = ? AND status != ?
               ORDER BY bucket_start""",
            (layer, ExperimentStatus.ARCHIVED.value),
        ).fetchall()
        cursor = 0.0
        for row in rows:
            if row["bucket_start"] - cursor >= traffic - 1e-12:
                return cursor
            cursor = max(cursor, row["bucket_end"])
        if 1.0 - cursor >= traffic - 1e-12:
            return cursor
        raise CapacityError(
            f"layer '{layer}' has no free slice of size {traffic:.2f}"
        )

    def _row_to_experiment(self, row: sqlite3.Row) -> Experiment:
        return Experiment(
            id=row["id"],
            name=row["name"],
            hypothesis=row["hypothesis"],
            layer=row["layer"],
            status=ExperimentStatus(row["status"]),
            traffic=row["traffic"],
            bucket_start=row["bucket_start"],
            bucket_end=row["bucket_end"],
            salt=row["salt"],
            variants=[Variant(**v) for v in json.loads(row["variants"])],
            metrics=[
                MetricSpec(
                    name=m["name"],
                    kind=MetricKind(m["kind"]),
                    cuped_covariate=m.get("cuped_covariate"),
                )
                for m in json.loads(row["metrics"])
            ],
            created_at=row["created_at"],
            started_at=row["started_at"],
            stopped_at=row["stopped_at"],
        )

    def get_experiment(self, experiment_id: str) -> Experiment:
        row = self._conn.execute(
            "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"experiment '{experiment_id}' not found")
        return self._row_to_experiment(row)

    def list_experiments(self) -> list[Experiment]:
        rows = self._conn.execute(
            "SELECT * FROM experiments ORDER BY created_at"
        ).fetchall()
        return [self._row_to_experiment(r) for r in rows]

    def set_experiment_status(
        self, experiment_id: str, status: ExperimentStatus
    ) -> Experiment:
        exp = self.get_experiment(experiment_id)
        allowed = {
            ExperimentStatus.DRAFT: {ExperimentStatus.RUNNING, ExperimentStatus.ARCHIVED},
            ExperimentStatus.RUNNING: {ExperimentStatus.STOPPED},
            ExperimentStatus.STOPPED: {ExperimentStatus.RUNNING, ExperimentStatus.ARCHIVED},
            ExperimentStatus.ARCHIVED: set(),
        }
        if status not in allowed[exp.status]:
            raise StateError(
                f"cannot move experiment from {exp.status.value} to {status.value}"
            )
        timestamp_col = None
        if status is ExperimentStatus.RUNNING and exp.started_at is None:
            timestamp_col = "started_at"
        elif status is ExperimentStatus.STOPPED:
            timestamp_col = "stopped_at"
        with self._lock:
            if timestamp_col:
                self._conn.execute(
                    f"UPDATE experiments SET status = ?, {timestamp_col} = ? WHERE id = ?",
                    (status.value, now(), experiment_id),
                )
            else:
                self._conn.execute(
                    "UPDATE experiments SET status = ? WHERE id = ?",
                    (status.value, experiment_id),
                )
            self._conn.commit()
        return self.get_experiment(experiment_id)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def record_exposure(self, event: ExposureEvent) -> None:
        with self._lock:
            # First exposure wins: a unit's variant never changes mid-flight.
            self._conn.execute(
                """INSERT OR IGNORE INTO exposures
                   (experiment_id, unit_id, variant, timestamp)
                   VALUES (?,?,?,?)""",
                (event.experiment_id, event.unit_id, event.variant, event.timestamp),
            )
            self._conn.commit()

    def record_metric_events(self, events: list[MetricEvent]) -> int:
        with self._lock:
            self._conn.executemany(
                """INSERT INTO metric_events (unit_id, metric, value, timestamp)
                   VALUES (?,?,?,?)""",
                [(e.unit_id, e.metric, e.value, e.timestamp) for e in events],
            )
            self._conn.commit()
        return len(events)

    def exposure_counts(self, experiment_id: str) -> dict[str, int]:
        rows = self._conn.execute(
            """SELECT variant, COUNT(*) AS n FROM exposures
               WHERE experiment_id = ? GROUP BY variant""",
            (experiment_id,),
        ).fetchall()
        return {r["variant"]: r["n"] for r in rows}

    def exposed_units(self, experiment_id: str) -> dict[str, list[str]]:
        """variant -> ordered list of exposed unit ids."""
        rows = self._conn.execute(
            """SELECT variant, unit_id FROM exposures
               WHERE experiment_id = ? ORDER BY timestamp, unit_id""",
            (experiment_id,),
        ).fetchall()
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(r["variant"], []).append(r["unit_id"])
        return out

    def unit_metric_totals(
        self, metric: str, unit_ids: list[str], since: float | None = None
    ) -> dict[str, float]:
        """Sum of a metric's event values per unit (missing units -> absent).

        `since` restricts to events at/after a timestamp — used to exclude
        pre-experiment data from outcome metrics while still allowing
        pre-experiment windows for CUPED covariates.
        """
        if not unit_ids:
            return {}
        totals: dict[str, float] = {}
        clause = "AND timestamp >= ?" if since is not None else ""
        for i in range(0, len(unit_ids), 500):
            chunk = unit_ids[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            params: list = [metric, *chunk]
            if since is not None:
                params.append(since)
            rows = self._conn.execute(
                f"""SELECT unit_id, SUM(value) AS total FROM metric_events
                    WHERE metric = ? AND unit_id IN ({placeholders}) {clause}
                    GROUP BY unit_id""",
                params,
            ).fetchall()
            for r in rows:
                totals[r["unit_id"]] = r["total"]
        return totals

    # ------------------------------------------------------------------
    # Runs (ML tracking)
    # ------------------------------------------------------------------

    def save_run(self, run: Run) -> Run:
        with self._lock:
            self._conn.execute(
                """INSERT INTO runs
                   (id, name, experiment_id, status, params, metrics,
                    artifacts, created_at, finished_at)
                   VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                     status = excluded.status,
                     params = excluded.params,
                     metrics = excluded.metrics,
                     artifacts = excluded.artifacts,
                     finished_at = excluded.finished_at""",
                (
                    run.id,
                    run.name,
                    run.experiment_id,
                    run.status.value,
                    json.dumps(run.params),
                    json.dumps(run.metrics),
                    json.dumps(run.artifacts),
                    run.created_at,
                    run.finished_at,
                ),
            )
            self._conn.commit()
        return run

    def get_run(self, run_id: str) -> Run:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"run '{run_id}' not found")
        return Run(
            id=row["id"],
            name=row["name"],
            experiment_id=row["experiment_id"],
            status=RunStatus(row["status"]),
            params=json.loads(row["params"]),
            metrics={
                k: [tuple(p) for p in v]
                for k, v in json.loads(row["metrics"]).items()
            },
            artifacts=json.loads(row["artifacts"]),
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    def list_runs(self, experiment_id: str | None = None) -> list[Run]:
        if experiment_id is None:
            rows = self._conn.execute(
                "SELECT id FROM runs ORDER BY created_at"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE experiment_id = ? ORDER BY created_at",
                (experiment_id,),
            ).fetchall()
        return [self.get_run(r["id"]) for r in rows]
