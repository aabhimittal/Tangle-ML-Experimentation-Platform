# Tangle — ML Experimentation Platform

An end-to-end experimentation platform in the spirit of Shopify's internal
tooling: deterministic traffic assignment, event-sourced metrics,
trustworthy statistics (SRM guardrails, Welch/z fixed-horizon tests,
always-valid sequential p-values, CUPED variance reduction), and ML run
tracking — behind a FastAPI service and a CLI.

## Quick start

```bash
pip install -e ".[dev]"
pytest                   # 48 tests
tangle demo              # simulate a full A/B test end-to-end and print the report
tangle serve --port 8000 # REST API (interactive docs at /docs)
```

## Architecture

```
tangle/
├── core/        domain models: Experiment, Variant, MetricSpec, events, Run
├── assignment/  deterministic SHA-256 bucketing + mutually-exclusive layers
├── stats/       distributions (no scipy), Welch t / 2-prop z, SRM chi-square,
│                mSPRT always-valid p-values, CUPED, report analyzer
├── storage/     SQLite (WAL) store: config, raw events, runs; layer capacity
├── tracking/    ML run tracking (params / metric history / artifacts)
├── api/         FastAPI service (factory pattern, pydantic schemas)
└── cli.py       serve / demo / results
```

### Design principles

- **Assignment is a pure function** of `(layer, salt, unit_id)` — stateless,
  reproducible on any server, no coordination. Exposures are logged as
  analytics events, not used as the source of truth.
- **Layers give mutual exclusion**: experiments in one layer own disjoint
  bucket slices (allocated atomically by the store); experiments in
  different layers overlap freely. Two independent hash streams keep layer
  inclusion and variant choice uncorrelated.
- **Analysis is recomputed from raw events** every time; exposed units with
  no metric events count as zeros (dropping them biases results).
- **Results you can peek at**: every comparison reports both a fixed-horizon
  p-value and an mSPRT always-valid p-value that is safe to check daily.
- **SRM guardrail**: a sample-ratio mismatch (chi-square p < 0.001) flags the
  entire report as untrustworthy.
- **CUPED** uses a pre-experiment covariate metric to shrink variance
  (declare `cuped_covariate` on a continuous metric).
- **Runs link to experiments**, so "which training config won the A/B test"
  is a query, not tribal knowledge.

## API sketch

```
POST /experiments                      create (auto-allocates layer slice)
POST /experiments/{id}/start|stop      lifecycle
GET  /experiments/{id}/assignment      deterministic variant + exposure logging
POST /events                           batch metric event ingestion
GET  /experiments/{id}/results         SRM + per-metric comparisons
POST /runs, /runs/{id}/metrics|params|artifacts|finish
GET  /runs?experiment_id=...           runs linked to an experiment
```

## License

MIT
