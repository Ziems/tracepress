# Watch an eval live in Grafana

Five models race through Terminal-Bench 4.1, live: a leaderboard that fills in as trials
finish, and an LM judge that reads every step as it happens and flags runs that are stuck or
heading for failure, while they're still running.

It's a replay of real runs (250 trials, 50 per model, from `example_harbor_jobs/tb41_models`),
launched together: every trial starts in the first few minutes, and everything inside a trial
keeps its recorded timing. The default `--speed 12` plays five minutes of agent time per minute;
the longest trial ends after about 40. `--speed 60` gets through it in about eight.

## Run it

```bash
cd examples/grafana-harbor
docker compose up -d
uv run python live.py ../../example_harbor_jobs/tb41_models/trials
```

Open <http://localhost:3000/d/tracepress-live-eval> while it plays. The judge needs
`OPENROUTER_API_KEY` (in the environment or `.env`); `--no-judge` runs the leaderboard alone.

The judge makes one LM call per step, about 22,000 for all 250 trials: roughly $4 on
GPT-6 Luna. Cold, those calls can't keep up with the replay, so warm the cache once (as fast as the
model allows, about 15 minutes), and every replay after that is free and identical:

```bash
uv run python live.py ../../example_harbor_jobs/tb41_models/trials --warm   # every LM call, into the cache
uv run python live.py ../../example_harbor_jobs/tb41_models/trials          # replays with the cached verdicts
uv run python stats.py ../../example_harbor_jobs/tb41_models/trials         # how good the warnings were
```

`--per-cell 1` tries it on a 50-trial sample first (one trial per model per task: about 4,600
judge calls, $0.65 to warm). The dashboard shows the time picker's range (the last hour by default): widen it to see a
replay that ended earlier. Before replaying again, start Grafana fresh with
`docker compose up -d --force-recreate`, so two replays don't add up.

## The dashboard

**Leaderboard.** Launched, running and finished; pass rate and spend so far, and spend on failed
runs. Donuts of passed, failed and still running: all trials, and one per model. *Can you call it
yet?*: each model's pass rate so far between its worst case (every unfinished trial fails) and
best case (every one passes). Fast trials finish first, so the early leaderboard misleads; the
ranges show when an order is settled. Pass rate over time shows the lead changing hands, and two
Pareto frontiers plot each model's pass rate against its time and cost per trial, with a dashed
line through the models no other beats on both; it redraws as results land.

**Running now.** Every running trial with how long it's been going, its step count, and the
judge's latest note on it. Stragglers rise to the top.

**Tasks.** A task board (each model's pass rate on each task), a one-line summary of what each
task asks, and per task a running summary of how runs are failing on it, rewritten as each
failure lands.

**Failure modes.** Each failed trial diagnosed from the judge's notes, its last steps and its
error (claimed success with a wrong answer, gave up, ran out of time, looped, broke the
environment, ...), as bars by model and a feed of one-line diagnoses.

**Early warning.** Each alert as it fires, while the trial is still running; then, as trials
finish, how often warnings came true (precision), how many failures were flagged (recall), and
the counts of caught failures, false alarms and missed failures.

## How it works

`live.py` is one TracePress run with eight outputs, each sent to Grafana by the OTLP sink:

| Output | What it is | Becomes |
|---|---|---|
| `trial_started` | a trial's first step | launched / running counts |
| `trial_result` | `src.trials`, when each finishes | the leaderboard |
| `frontier` | every model's point after each result, `explode`d from a running tally | the Pareto frontiers |
| `early_warning` | an `lm_fold` over each trial's steps, `emit="update"` | the alert feed |
| `warning_outcome` | the judge's final verdict joined to the trial's result | caught / missed / precision |
| `task_summary` | an `lm_map` over each task's first step | what each task asks |
| `failure` | an `lm_map` over each failed trial's judge notes and last steps | failure modes |
| `task_story` | an `lm_reduce` over each task's failures, `emit="update"` | how runs fail per task |

- `tp.replay(..., start=t0)` puts the steps and trials tables on one clock, so a trial's
  result lands right after its last step.
- `LaunchedTogether` moves every trial to start at once (the five models ran on different
  days), keeping each trial's own timing.
- `tp.to({...})` runs every output in one pass: the judge's LM calls are made once, though
  four outputs build on them.
- `tp.sinks.otlp(..., updates=True)` sends the judge's running verdict after every step, as Loki
  log records; spans wait for the final version.

`make_dashboard.py [models.json]` writes `provisioning/dashboards/live-eval.json`; Grafana reloads it within
seconds of a change.

## Share it

To let people watch without installing anything, record a race once with
`live.py <trials> --record race.pkl.gz` and play it on a loop on a small server: `play.py` sends
the recording to Grafana at the pace it was recorded, with no LM calls and almost no CPU.
`deploy/` has the setup: anonymous read-only Grafana behind HTTPS, a cache that lets viewers
share queries, and the loop. A copy runs at https://dashboard-demo.tracepress.ai.

## Notes

- Costs are the harness's own `cost_usd`; GPT-6.2 Astra's runs report none.
- A trial stays flagged once flagged, even if the judge later thinks it recovered.
- The judge watches for stuck and failing behavior. Runs that fail by confidently finishing
  with a wrong answer look healthy step by step, and are most of what it misses.
