# Tangle — ML Experimentation Platform

An end-to-end experimentation platform in the spirit of Shopify's internal
tooling: deterministic traffic assignment with targeting and layers,
event-sourced metrics, statistics that hold up under real operating
conditions, and ML run tracking — behind a FastAPI service and a CLI.

No numerical dependencies. Every distribution, test, and quantile is
implemented from scratch and checked against known values or Monte Carlo.

## Quick start

```bash
pip install -e ".[dev]"
pytest                     # 330 tests
tangle demo                # simulate a full rollout end-to-end and print the report
tangle plan 0.10 0.05      # sample size for a 5% lift on a 10% baseline
tangle serve --port 8000   # REST API (interactive docs at /docs)
```

## Architecture

```
tangle/
├── core/        domain models: Experiment, Variant, MetricSpec, events, Run
├── assignment/  deterministic SHA-256 bucketing, mutually-exclusive layers,
│                targeting rules, switchback intervals, Thompson sampling
├── stats/       distributions, frequentist tests, SRM, mSPRT, CUPED,
│                delta-method ratios, winsorization, multiple-comparison
│                correction, power/MDE, Bayesian decisions, guardrails
├── storage/     SQLite (WAL) store: config, raw events, runs, exclusions,
│                unit attributes, audit log; layer capacity and ramping
├── tracking/    ML run tracking (params / metric history / artifacts)
├── api/         FastAPI service (factory pattern, pydantic schemas)
└── cli.py       serve / demo / results / ramp / exclude / audit / plan
```

## Design principles

- **Assignment is a pure function** of `(layer, salt, unit_id)` — stateless,
  reproducible on any server, no coordination. Exposures are logged as
  analytics events, not used as the source of truth.
- **Layers give mutual exclusion**: experiments in one layer own disjoint
  bucket slices (allocated atomically by the store); experiments in
  different layers overlap freely. Two independent hash streams keep layer
  inclusion and variant choice uncorrelated.
- **Analysis is recomputed from raw events** every time; exposed units with
  no metric events count as zeros (dropping them biases results).
- **Every report carries a decision**, not just a table of p-values.

## What the statistics are guarding against

Each of these exists because the obvious implementation produces a
confidently wrong answer.

**Peeking.** Fixed-horizon p-values are valid at exactly one
pre-committed look. Dashboards get read daily. Every comparison also
reports an mSPRT always-valid p-value that is safe to stop on at any
time.

**Sample-ratio mismatch.** If the observed split diverges from the
configured one (chi-square p < 0.001), something upstream is broken and
the whole report is flagged untrustworthy rather than merely annotated.

**Analysis-unit mismatch.** Clicks per impression is randomized on users
but measured on impressions. Treating events as independent understates
the variance — in simulation, 95% intervals that cover the truth 66% of
the time. Ratio metrics use delta-method variance on the randomization
unit.

**Heavy tails.** One user spending 500k decides the experiment. Optional
winsorization at a *pooled* percentile caps the tail; the cap must be
pooled, because capping each arm at its own percentile applies a
different transform to each and biases the difference being measured.

**Multiple comparisons.** Twenty metrics against three variants is sixty
tests, so roughly three "wins" on pure noise. Success metrics are
corrected as a family (Benjamini-Hochberg). Guardrails are deliberately
left out — making a guardrail harder to trip is backwards.

**Guardrails read as passing.** "Not significant" on an underpowered
guardrail means the data could not tell, not that the metric is safe.
Guardrails are tested for non-inferiority against a declared margin and
return three verdicts: `pass`, `fail`, and `inconclusive` — the last of
which blocks a launch and reports how much more traffic would resolve it.

**Unreadable nulls.** "No effect" and "we could not have seen an effect"
are different findings. Every comparison reports the effect it could
actually have detected, judged against a per-metric practical
significance threshold.

**Significance as a decision rule.** A tiny certain win and a huge noisy
win can share a p-value. Each comparison also reports P(treatment better)
and the expected loss from shipping — the quantity a launch threshold
should key on.

**Simpson's paradox.** With unequal segment mixes between arms — which a
botched ramp produces easily — the treatment can win in every segment and
lose overall, with no top-level SRM to catch it. Segment analysis flags
it explicitly.

**CUPED.** A pre-experiment covariate shrinks variance by (1 - ρ²); at
ρ = 0.7 that is half the samples for the same power.

## Operating an experiment

**Targeting.** Eligibility is a stored JSON rule
(`eq`/`ne`/`in`/`gt`/`exists`/`and`/`or`/`not`), evaluated *before* an
exposure is logged — an ineligible unit was never in the experiment, and
logging it dilutes both arms. Serving is total: a missing attribute or a
type mismatch excludes rather than raising, because an experiment config
must not be able to take down the assignment path. `validate_rule` is
correspondingly strict at creation time.

**Ramping.** `ramp_experiment` grows a slice at its upper end only, so no
already-exposed unit can change variant or fall out of the experiment.
Ramping down is refused rather than silently evicting units that have
already seen the treatment. Variant weights are not rampable for the same
reason.

**Idempotent ingestion.** Event pipelines are at-least-once. Events
carrying an `event_key` are accepted at most once, so a redelivered batch
cannot double-count revenue; unkeyed events still repeat, because a unit
really can convert twice.

**Exclusions.** Bots, internal accounts, and confirmed fraud are recorded
rather than deleted, and applied at read time to exposure counts *and*
metric totals. Filtering only one of the two makes a bot purge look
exactly like a sample-ratio mismatch.

**Analysis windows.** Once an experiment stops, its report stops moving.
Late events keep arriving for days; letting them in means a conclusion
that changes after the decision was made.

**Audit log.** Ramps, lifecycle changes, and exclusions are append-only,
so "why did the numbers move on Tuesday?" is answerable.

## Beyond the standard A/B test

**Switchback experiments** for marketplaces, where user-level
randomization violates SUTVA — treatment and control ride the same driver
pool, both arms move, and the effect washes out. Time is randomized
instead, with a burn-in window for carryover. Crucially, the analysis
unit is the interval, not the event: a 6-hour test at 30-minute intervals
has twelve observations, not 400,000 orders.

**Thompson-sampling bandits** for regret-sensitive work — short campaigns,
creative selection — where half the traffic on a visible loser is pure
cost. Allocation is a reproducible snapshot fed to the same deterministic
hash, so returning units keep their variant, and every arm keeps a floor
so the final read-out stays interpretable.

**Power planning** before launch, so an experiment that cannot reach
significance is not run at all.

## API sketch

```
POST /experiments                      create (targeting, guardrails, ratio metrics)
POST /experiments/{id}/start|stop      lifecycle
POST /experiments/{id}/ramp            increase traffic share
GET  /experiments/{id}/assignment      deterministic variant (no targeting context)
POST /experiments/{id}/assignment      variant + targeting attributes
GET  /experiments/{id}/audit           configuration history
POST /events                           batch ingestion, idempotent on event_key
GET  /experiments/{id}/results         SRM, comparisons, guardrails, decision
     ?segment_by=platform              + per-segment breakdown
POST /units/{id}/exclude               bot / fraud exclusion
POST /power/sample-size                planning calculator
POST /bandit/allocation                Thompson sampling weights
POST /runs, /runs/{id}/metrics|params|artifacts|finish
GET  /runs?experiment_id=...           runs linked to an experiment
```

## Run tracking

Runs link to experiments, so "which training config won the A/B test" is
a query rather than tribal knowledge: a run produces a model, the model
ships behind a variant, and the online experiment decides whether it wins.

## License

MIT
