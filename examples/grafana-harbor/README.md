# Watch an eval live in Grafana

Five models race through Terminal-Bench 4.1, live: a leaderboard that fills in as trials
finish, and an LM judge that reads every step as it happens and flags runs that are stuck or
heading for failure, while they're still running.

It's a replay of real runs (250 trials, 50 per model, from `example_harbor_jobs/tb41_models`),
launched together: every trial starts in the first few minutes, and everything inside a trial
keeps its recorded timing. `--speed 60` plays an hour of agent time per minute; the longest
trial ends after about eight.

## Run it

```bash
cd examples/grafana-harbor
docker compose up -d
uv run python live.py ../../example_harbor_jobs/tb41_models/trials --speed 60
```

Open <http://localhost:3000/d/tracepress-live-eval> while it plays. The judge needs
`OPENROUTER_API_KEY` (in the environment or `.env`); `--no-judge` runs the leaderboard alone.

The judge makes one LM call per step, about 22,000 for all 250 trials: roughly $4 on
GPT-6 Luna. Cold, those calls can't keep up with 60x, so warm the cache once (as fast as the
model allows, about 15 minutes), and every replay after that is free and identical:

```bash
uv run python stats.py ../../example_harbor_jobs/tb41_models/trials   # warms the cache, prints the scores
uv run python live.py ../../example_harbor_jobs/tb41_models/trials    # replays with the cached verdicts
```

`--limit 12` tries it on a dozen trials first.

## The dashboard

**The race.** Trials launched, running and finished; the pass rate and spend so far; a live
leaderboard per model (pass rate, dollars per pass, early warnings); passes, running trials and
spend over time.

**Early warning.** Each alert as it fires (model, task, the step, and what the judge saw); how
the warnings turned out as trials finish: caught (flagged, then failed), false alarm (flagged,
then passed), missed and clean passes; precision and recall so far; and every flagged trial
with its outcome.

## How it works

`live.py` is one TracePress run with four outputs, each sent to Grafana by the OTLP sink:

| Output | What it is | Becomes |
|---|---|---|
| `trial_started` | a trial's first step | launched / running counts |
| `trial_result` | `src.trials`, when each finishes | the leaderboard |
| `early_warning` | an `lm_fold` over each trial's steps, `emit="update"` | the alert feed |
| `warning_outcome` | the judge's final verdict joined to the trial's result | caught / missed / precision |

- `tp.replay(..., start=t0)` puts the steps and trials tables on one clock, so a trial's
  result lands right after its last step.
- `LaunchedTogether` moves every trial to start at once (the five models ran on different
  days), keeping each trial's own timing.
- `tp.to({...})` runs all four outputs in one pass: the judge's LM calls are made once, though
  two outputs read them.
- `tp.sinks.otlp(..., updates=True)` sends the judge's running verdict after every step, as Loki
  log records; spans wait for the final version.

`make_dashboard.py` writes `provisioning/dashboards/live-eval.json`; Grafana reloads it within
seconds of a change.

## Notes

- Costs are the harness's own `cost_usd`; GPT-6.2 Astra's runs report none.
- A trial stays flagged once flagged, even if the judge later thinks it recovered.
- The judge watches for stuck and failing behavior. Runs that fail by confidently finishing
  with a wrong answer look healthy step by step, and are most of what it misses.
