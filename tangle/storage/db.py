"""SQLite-backed store.

Design notes:
- Raw events (exposures, metric events) are append-only; analysis always
  recomputes from them. No pre-aggregation to drift out of sync.
- Layer capacity is managed here: creating an experiment atomically
  allocates a free, disjoint slice of its layer's [0, 1) bucket space, so
  mutual exclusion is a storage invariant rather than a caller convention.
- Ingestion is idempotent when the caller supplies an event key. Every
  real event pipeline delivers at-least-once, so a retried batch would
  otherwise double-count revenue.
- Exclusions (bots, internal accounts, fraud) are recorded rather than
  deleted, and applied uniformly at read time — to exposure counts and
  to metric totals alike, so the SRM check and the metrics always see
  the same population.
- WAL mode + a single connection per Store keeps this correct for the
  single-process service; the repository interface is the seam where a
  Postgres implementation would slot in.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass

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
    timestamp REAL NOT NULL,
    event_key TEXT
);
CREATE INDEX IF NOT EXISTS idx_metric_events_unit
    ON metric_events (metric, unit_id);
-- The idempotency index over event_key is created in _migrate() rather
-- than here: on a database predating that column, this script runs
-- before the ALTER that adds it.
CREATE TABLE IF NOT EXISTS excluded_units (
    unit_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS unit_attributes (
    unit_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,  -- JSON-encoded, so types survive the round trip
    updated_at REAL NOT NULL,
    PRIMARY KEY (unit_id, key)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,
    actor TEXT NOT NULL,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log (entity_id, id);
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

# Columns added after the first release. SQLite cannot add a column
# conditionally, so the store checks and ALTERs on open — an existing
# database file keeps working across an upgrade instead of failing on
# the first query that mentions a new column.
_ADDED_COLUMNS = {
    "experiments": [("targeting", "TEXT")],
    "metric_events": [("event_key", "TEXT")],
}

# Applied to every analysis read so exposures and metrics always agree
# on which units are in the experiment.
_NOT_EXCLUDED = (
    "AND unit_id NOT IN (SELECT unit_id FROM excluded_units)"
)


@dataclass
class IngestResult:
    """Outcome of a metric-event batch."""

    accepted: int
    duplicates: int

    @property
    def submitted(self) -> int:
        return self.accepted + self.duplicates


def _metric_to_json(metric: MetricSpec) -> dict:
    return {
        "name": metric.name,
        "kind": metric.kind.value,
        "cuped_covariate": metric.cuped_covariate,
        "denominator": metric.denominator,
        "winsorize_percentile": metric.winsorize_percentile,
        "minimum_detectable_effect": metric.minimum_detectable_effect,
        "is_guardrail": metric.is_guardrail,
        "guardrail_margin": metric.guardrail_margin,
        "higher_is_better": metric.higher_is_better,
    }


def _metric_from_json(payload: dict) -> MetricSpec:
    """Tolerant of rows written before the newer fields existed."""
    return MetricSpec(
        name=payload["name"],
        kind=MetricKind(payload["kind"]),
        cuped_covariate=payload.get("cuped_covariate"),
        denominator=payload.get("denominator"),
        winsorize_percentile=payload.get("winsorize_percentile"),
        minimum_detectable_effect=payload.get("minimum_detectable_effect"),
        is_guardrail=payload.get("is_guardrail", False),
        guardrail_margin=payload.get("guardrail_margin", 0.0),
        higher_is_better=payload.get("higher_is_better", True),
    )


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
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        for table, columns in _ADDED_COLUMNS.items():
            existing = {
                row["name"]
                for row in self._conn.execute(f"PRAGMA table_info({table})")
            }
            for name, column_type in columns:
                if name not in existing:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {column_type}"
                    )
        # The idempotency index cannot exist until its column does.
        self._conn.execute(
            """CREATE UNIQUE INDEX IF NOT EXISTS idx_metric_events_key
               ON metric_events (event_key) WHERE event_key IS NOT NULL"""
        )

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_metrics(metrics: list[MetricSpec]) -> None:
        """Catch metric misconfiguration at creation time.

        Everything here would otherwise surface as a confusing analysis
        result — or an exception on the reporting path — long after the
        experiment has been collecting data.
        """
        if len({m.name for m in metrics}) != len(metrics):
            raise ValidationError("metric names must be unique")
        for metric in metrics:
            if not metric.name:
                raise ValidationError("metric names must be non-empty")
            if metric.kind is MetricKind.RATIO and not metric.denominator:
                raise ValidationError(
                    f"ratio metric '{metric.name}' needs a 'denominator' metric"
                )
            if metric.kind is not MetricKind.RATIO and metric.denominator:
                raise ValidationError(
                    f"metric '{metric.name}' is not a ratio but sets a denominator"
                )
            if metric.denominator == metric.name:
                raise ValidationError(
                    f"metric '{metric.name}' cannot be its own denominator"
                )
            if metric.cuped_covariate == metric.name:
                raise ValidationError(
                    f"metric '{metric.name}' cannot be its own CUPED covariate"
                )
            if metric.winsorize_percentile is not None and not (
                0 < metric.winsorize_percentile <= 100
            ):
                raise ValidationError(
                    f"winsorize_percentile for '{metric.name}' must be in (0, 100]"
                )
            if metric.guardrail_margin < 0:
                raise ValidationError(
                    f"guardrail_margin for '{metric.name}' must be >= 0"
                )
            if (
                metric.minimum_detectable_effect is not None
                and metric.minimum_detectable_effect <= 0
            ):
                raise ValidationError(
                    f"minimum_detectable_effect for '{metric.name}' must be > 0"
                )
            if metric.is_guardrail and metric.kind is MetricKind.RATIO:
                # Non-inferiority on a ratio metric is well-defined, but
                # the margin would be relative to a ratio, which is a
                # different thing than the caller usually means.
                if metric.guardrail_margin == 0:
                    raise ValidationError(
                        f"ratio guardrail '{metric.name}' needs an explicit margin"
                    )

    def create_experiment(self, exp: Experiment, actor: str = "system") -> Experiment:
        from tangle.assignment.targeting import validate_rule

        if not exp.variants or len(exp.variants) < 2:
            raise ValidationError("an experiment needs at least 2 variants")
        if len({v.key for v in exp.variants}) != len(exp.variants):
            raise ValidationError("variant keys must be unique")
        if any(v.weight <= 0 for v in exp.variants):
            raise ValidationError("variant weights must be > 0")
        if sum(1 for v in exp.variants if v.is_control) > 1:
            raise ValidationError("at most one variant may be the control")
        if not (0 < exp.traffic <= 1):
            raise ValidationError("traffic must be in (0, 1]")
        if not exp.metrics:
            raise ValidationError("an experiment needs at least one metric")
        self._validate_metrics(exp.metrics)
        validate_rule(exp.targeting)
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
                    targeting, created_at, started_at, stopped_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                    json.dumps([_metric_to_json(m) for m in exp.metrics]),
                    json.dumps(exp.targeting) if exp.targeting else None,
                    exp.created_at,
                    exp.started_at,
                    exp.stopped_at,
                ),
            )
            self._conn.commit()
        self.record_audit(
            "experiment",
            exp.id,
            "created",
            {"name": exp.name, "layer": exp.layer, "traffic": exp.traffic},
            actor,
        )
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
        targeting = row["targeting"] if "targeting" in row.keys() else None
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
            metrics=[_metric_from_json(m) for m in json.loads(row["metrics"])],
            targeting=json.loads(targeting) if targeting else None,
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
        self.record_audit(
            "experiment", experiment_id, status.value, {"from": exp.status.value}
        )
        return self.get_experiment(experiment_id)

    def ramp_experiment(
        self, experiment_id: str, traffic: float, actor: str = "system"
    ) -> Experiment:
        """Increase an experiment's share of its layer, mid-flight.

        Ramping is the normal way an experiment goes live: 1%, then 5%,
        then 50%. It is also an easy way to destroy one, because the
        obvious implementations silently reassign users.

        The invariant this enforces is that **no already-exposed unit may
        change variant or lose eligibility**. Assignment is a pure
        function of the unit's hash position against [bucket_start,
        bucket_end), so the slice may only ever grow at its upper end:
        bucket_start never moves, every unit previously inside stays
        inside with the same variant, and the new traffic comes entirely
        from units that were never in the experiment.

        Consequently a ramp *down* is refused. It would evict units that
        have already seen the treatment, and they would keep the
        behaviour it caused while disappearing from the denominator —
        which biases the result in whichever direction the treatment
        worked. Stop the experiment instead.

        Variant weights are deliberately not rampable for the same
        reason: changing them re-slices the variant hash space and
        reassigns existing units.
        """
        exp = self.get_experiment(experiment_id)
        if exp.status is ExperimentStatus.ARCHIVED:
            raise StateError("cannot ramp an archived experiment")
        if not (0 < traffic <= 1):
            raise ValidationError("traffic must be in (0, 1]")
        if traffic < exp.traffic - 1e-12:
            raise ValidationError(
                f"cannot ramp '{exp.name}' down from {exp.traffic:.4f} to "
                f"{traffic:.4f}: units already exposed would be evicted from "
                "the experiment while keeping the behaviour it caused"
            )
        if abs(traffic - exp.traffic) <= 1e-12:
            return exp

        new_end = exp.bucket_start + traffic
        if new_end > 1.0 + 1e-12:
            raise CapacityError(
                f"ramping to {traffic:.4f} would run past the end of layer "
                f"'{exp.layer}'"
            )
        with self._lock:
            # The next neighbour above us in the layer caps the ramp.
            neighbour = self._conn.execute(
                """SELECT MIN(bucket_start) AS next_start FROM experiments
                   WHERE layer = ? AND status != ? AND id != ?
                     AND bucket_start >= ?""",
                (
                    exp.layer,
                    ExperimentStatus.ARCHIVED.value,
                    exp.id,
                    exp.bucket_end - 1e-12,
                ),
            ).fetchone()
            ceiling = neighbour["next_start"] if neighbour else None
            if ceiling is not None and new_end > ceiling + 1e-12:
                raise CapacityError(
                    f"ramping '{exp.name}' to {traffic:.4f} would overlap the "
                    f"next experiment in layer '{exp.layer}'"
                )
            self._conn.execute(
                "UPDATE experiments SET traffic = ?, bucket_end = ? WHERE id = ?",
                (traffic, new_end, exp.id),
            )
            self._conn.commit()
        self.record_audit(
            "experiment",
            exp.id,
            "ramped",
            {"from": exp.traffic, "to": traffic},
            actor,
        )
        return self.get_experiment(experiment_id)

    def layer_usage(self, layer: str) -> list[tuple[str, float, float]]:
        """Occupied slices in a layer as (experiment_id, start, end)."""
        rows = self._conn.execute(
            """SELECT id, bucket_start, bucket_end FROM experiments
               WHERE layer = ? AND status != ? ORDER BY bucket_start""",
            (layer, ExperimentStatus.ARCHIVED.value),
        ).fetchall()
        return [(r["id"], r["bucket_start"], r["bucket_end"]) for r in rows]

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

    def record_metric_events(self, events: list[MetricEvent]) -> IngestResult:
        """Append metric events, ignoring ones already seen.

        Every production event pipeline is at-least-once: consumers
        restart mid-batch, producers retry on timeout, backfills overlap
        with live traffic. Without a key, a redelivered batch adds the
        revenue a second time and the treatment arm "wins".

        An event carrying an `event_key` is inserted at most once, ever.
        Events without one are always appended, because a user genuinely
        can purchase twice for the same amount in the same second.
        """
        if not events:
            return IngestResult(0, 0)
        for event in events:
            # SQLite has no NaN: it stores one as NULL, which SUM() then
            # skips. A producer bug would silently drop data instead of
            # being caught, so reject non-finite values at the boundary.
            if not math.isfinite(event.value):
                raise ValidationError(
                    f"metric '{event.metric}' for unit '{event.unit_id}' has a "
                    f"non-finite value ({event.value})"
                )
            if not event.unit_id or not event.metric:
                raise ValidationError("metric events need a unit_id and a metric")
        accepted = 0
        with self._lock:
            for event in events:
                cursor = self._conn.execute(
                    """INSERT OR IGNORE INTO metric_events
                       (unit_id, metric, value, timestamp, event_key)
                       VALUES (?,?,?,?,?)""",
                    (
                        event.unit_id,
                        event.metric,
                        event.value,
                        event.timestamp,
                        event.event_key,
                    ),
                )
                accepted += cursor.rowcount
            self._conn.commit()
        return IngestResult(accepted, len(events) - accepted)

    # ------------------------------------------------------------------
    # Exclusions
    # ------------------------------------------------------------------

    def exclude_unit(
        self, unit_id: str, reason: str, actor: str = "system"
    ) -> None:
        """Drop a unit from analysis without deleting its data.

        Bots, load tests, internal accounts, and confirmed fraud all have
        to come out of the numbers, but deleting the rows destroys the
        audit trail and makes the exclusion irreversible. Recording the
        exclusion keeps both the raw events and the reason.
        """
        if not unit_id:
            raise ValidationError("unit_id must be non-empty")
        with self._lock:
            self._conn.execute(
                """INSERT INTO excluded_units (unit_id, reason, created_at)
                   VALUES (?,?,?)
                   ON CONFLICT(unit_id) DO UPDATE SET reason = excluded.reason""",
                (unit_id, reason, now()),
            )
            self._conn.commit()
        self.record_audit("unit", unit_id, "excluded", {"reason": reason}, actor)

    def include_unit(self, unit_id: str, actor: str = "system") -> bool:
        """Reverse an exclusion. Returns whether one was in place."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM excluded_units WHERE unit_id = ?", (unit_id,)
            )
            self._conn.commit()
        if cursor.rowcount:
            self.record_audit("unit", unit_id, "included", {}, actor)
        return bool(cursor.rowcount)

    def excluded_units(self) -> dict[str, str]:
        """unit_id -> reason."""
        rows = self._conn.execute(
            "SELECT unit_id, reason FROM excluded_units"
        ).fetchall()
        return {r["unit_id"]: r["reason"] for r in rows}

    def is_excluded(self, unit_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM excluded_units WHERE unit_id = ?", (unit_id,)
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Reads for analysis
    # ------------------------------------------------------------------

    def exposure_counts(
        self, experiment_id: str, include_excluded: bool = False
    ) -> dict[str, int]:
        """Exposures per variant.

        Excluded units come out here as well as out of the metrics. If
        they were filtered from only one of the two, the SRM check and
        the metric denominators would disagree about who is in the
        experiment — and a large bot exclusion would look exactly like a
        sample-ratio mismatch.
        """
        clause = "" if include_excluded else _NOT_EXCLUDED
        rows = self._conn.execute(
            f"""SELECT variant, COUNT(*) AS n FROM exposures
                WHERE experiment_id = ? {clause} GROUP BY variant""",
            (experiment_id,),
        ).fetchall()
        return {r["variant"]: r["n"] for r in rows}

    def exposed_units(
        self, experiment_id: str, include_excluded: bool = False
    ) -> dict[str, list[str]]:
        """variant -> ordered list of exposed unit ids."""
        clause = "" if include_excluded else _NOT_EXCLUDED
        rows = self._conn.execute(
            f"""SELECT variant, unit_id FROM exposures
                WHERE experiment_id = ? {clause}
                ORDER BY timestamp, unit_id""",
            (experiment_id,),
        ).fetchall()
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(r["variant"], []).append(r["unit_id"])
        return out

    def unit_metric_totals(
        self,
        metric: str,
        unit_ids: list[str],
        since: float | None = None,
        until: float | None = None,
    ) -> dict[str, float]:
        """Sum of a metric's event values per unit (missing units -> absent).

        `since` restricts to events at/after a timestamp — used to exclude
        pre-experiment data from outcome metrics while still allowing
        pre-experiment windows for CUPED covariates. `until` bounds the
        other end, so a stopped experiment's report stops moving as late
        events trickle in.
        """
        if not unit_ids:
            return {}
        totals: dict[str, float] = {}
        clauses = ""
        bounds: list[float] = []
        if since is not None:
            clauses += " AND timestamp >= ?"
            bounds.append(since)
        if until is not None:
            clauses += " AND timestamp <= ?"
            bounds.append(until)
        for i in range(0, len(unit_ids), 500):
            chunk = unit_ids[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"""SELECT unit_id, SUM(value) AS total FROM metric_events
                    WHERE metric = ? AND unit_id IN ({placeholders}) {clauses}
                    GROUP BY unit_id""",
                [metric, *chunk, *bounds],
            ).fetchall()
            for r in rows:
                totals[r["unit_id"]] = r["total"]
        return totals

    # ------------------------------------------------------------------
    # Unit attributes (targeting context + segmentation)
    # ------------------------------------------------------------------

    def set_unit_attributes(self, unit_id: str, attributes: dict) -> None:
        """Persist the context an assignment was made with.

        The same values do double duty: targeting evaluates them at
        serve time, and segment analysis groups by them afterwards.
        Storing what was actually sent — rather than looking the user up
        later — keeps the segmentation faithful to the state at the
        moment of assignment.
        """
        if not attributes:
            return
        timestamp = now()
        with self._lock:
            self._conn.executemany(
                """INSERT INTO unit_attributes (unit_id, key, value, updated_at)
                   VALUES (?,?,?,?)
                   ON CONFLICT(unit_id, key) DO UPDATE SET
                     value = excluded.value, updated_at = excluded.updated_at""",
                [
                    (unit_id, key, json.dumps(value), timestamp)
                    for key, value in attributes.items()
                ],
            )
            self._conn.commit()

    def get_unit_attributes(self, unit_id: str) -> dict:
        rows = self._conn.execute(
            "SELECT key, value FROM unit_attributes WHERE unit_id = ?", (unit_id,)
        ).fetchall()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def attribute_values(self, unit_ids: list[str], key: str) -> dict[str, object]:
        """unit_id -> value for one attribute, over many units."""
        if not unit_ids:
            return {}
        out: dict[str, object] = {}
        for i in range(0, len(unit_ids), 500):
            chunk = unit_ids[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"""SELECT unit_id, value FROM unit_attributes
                    WHERE key = ? AND unit_id IN ({placeholders})""",
                [key, *chunk],
            ).fetchall()
            for r in rows:
                out[r["unit_id"]] = json.loads(r["value"])
        return out

    def attribute_keys(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT key FROM unit_attributes ORDER BY key"
        ).fetchall()
        return [r["key"] for r in rows]

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------

    def record_audit(
        self,
        entity_type: str,
        entity_id: str,
        action: str,
        detail: dict | None = None,
        actor: str = "system",
    ) -> None:
        """Append-only record of every configuration change.

        "Why did the numbers move on Tuesday?" is answerable only if
        ramps, stops, and exclusions left a trail.
        """
        with self._lock:
            self._conn.execute(
                """INSERT INTO audit_log
                   (entity_type, entity_id, action, detail, actor, timestamp)
                   VALUES (?,?,?,?,?,?)""",
                (
                    entity_type,
                    entity_id,
                    action,
                    json.dumps(detail or {}),
                    actor,
                    now(),
                ),
            )
            self._conn.commit()

    def audit_log(
        self, entity_id: str | None = None, limit: int = 100
    ) -> list[dict]:
        if entity_id is None:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM audit_log WHERE entity_id = ? ORDER BY id DESC LIMIT ?",
                (entity_id, limit),
            ).fetchall()
        return [
            {
                "entity_type": r["entity_type"],
                "entity_id": r["entity_id"],
                "action": r["action"],
                "detail": json.loads(r["detail"]),
                "actor": r["actor"],
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]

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
