"""ML run tracking: params, metric history, artifacts per run.

The point of putting run tracking inside an experimentation platform is
the link: a training run produces a model, the model ships behind a
variant, and the online experiment decides whether it wins. `Run.
experiment_id` is that link, so "which training config won the A/B test"
is a single join instead of tribal knowledge.
"""

from __future__ import annotations

from tangle.core.models import Run, RunStatus, now
from tangle.exceptions import StateError
from tangle.storage.db import Store


class RunTracker:
    def __init__(self, store: Store):
        self.store = store

    def start_run(
        self,
        name: str,
        params: dict[str, str] | None = None,
        experiment_id: str | None = None,
    ) -> Run:
        if experiment_id is not None:
            self.store.get_experiment(experiment_id)  # raises if missing
        run = Run(name=name, params=dict(params or {}), experiment_id=experiment_id)
        return self.store.save_run(run)

    def log_params(self, run_id: str, params: dict[str, str]) -> Run:
        run = self._open_run(run_id)
        run.params.update(params)
        return self.store.save_run(run)

    def log_metric(
        self, run_id: str, name: str, value: float, step: int | None = None
    ) -> Run:
        run = self._open_run(run_id)
        history = run.metrics.setdefault(name, [])
        if step is None:
            step = history[-1][0] + 1 if history else 0
        history.append((step, float(value)))
        return self.store.save_run(run)

    def log_artifact(self, run_id: str, name: str, uri: str) -> Run:
        run = self._open_run(run_id)
        run.artifacts[name] = uri
        return self.store.save_run(run)

    def finish_run(self, run_id: str, status: RunStatus = RunStatus.FINISHED) -> Run:
        run = self._open_run(run_id)
        run.status = status
        run.finished_at = now()
        return self.store.save_run(run)

    def best_run(
        self, metric: str, maximize: bool = True, experiment_id: str | None = None
    ) -> Run | None:
        candidates = [
            (run.latest_metric(metric), run)
            for run in self.store.list_runs(experiment_id)
        ]
        scored = [(v, r) for v, r in candidates if v is not None]
        if not scored:
            return None
        scored.sort(key=lambda pair: pair[0], reverse=maximize)
        return scored[0][1]

    def _open_run(self, run_id: str) -> Run:
        run = self.store.get_run(run_id)
        if run.status is not RunStatus.RUNNING:
            raise StateError(f"run '{run_id}' is {run.status.value}, not running")
        return run
