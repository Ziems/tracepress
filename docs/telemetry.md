---
title: "Telemetry"
---

TracePress sends anonymous usage events to PostHog. They help us see which models, operators,
pipelines and features people use. The first time it sends, it prints a
one-time notice.

## Events

- `run_completed`: one per run. A run that only reads a source (no operators, no LM calls),
  such as counting a table's rows, sends nothing unless it fails.
- `run_progress`: every 5 minutes while a run is still going and has made LM calls since the
  last event, so a live pipeline's usage arrives as it happens. Each event carries only the
  counts since the one before it, and `run_completed` carries the rest. A run's totals are the
  sum over its events, which share a random `run_id`.
- `optimize_completed`: one per `table.optimize(...)`. The runs it makes while trying prompts
  don't send their own events.
- `server_started`: when `tracepress serve` (or `serve_in_thread`) starts.
- `pipeline_registered`: each time a client registers a pipeline on a server. A registered
  pipeline sends `run_progress` while it runs, and its `run_completed` when it stops.
- `sinks_used`: each time a pipeline starts writing to sinks, with `table.to(...)` or on a server.
- `sinks_closed`: when those sinks close, with how many rows they wrote and how many writes failed.

## What is sent

- TracePress, DSPy and Python versions, and the OS name.
- How the run ended: `completed`, `failed`, or `stopped` (cancelled or interrupted, which is
  how a live run ends; it doesn't count as a failure). On failure, the exception class name is
  sent, but only for built-in, TracePress, DSPy or litellm exceptions. Anything else is sent as
  `"other"`. Whether the run was a server's registered pipeline.
- Duration, and counts of LM calls, errors, retries and tokens.
  Token counts include the prompt and completion tokens of calls answered from DSPy's disk
  cache (`cached_prompt_tokens`, `cached_completion_tokens`), overall and per model.
- For each model, the gateway and the model name, e.g. `openrouter` + `openai/gpt-6-luna`.
  Portkey provider slugs, endpoints and fine-tune ids are stripped.
- How many of each operator the plan has (`lm_map`, `filter`, `edit` for a `rerun`, …), the
  kinds of sources (`harbor`, `atif`, `server`, …), which built-in pipelines ran, and whether
  the run recorded lineage.
- For `optimize`: the optimizer, which kind of LM step was tuned, whether the metric is a
  column or a function, how many labels and held-out labels, the budget, how many prompts it
  tried and kept, LM calls and duration. Never the scores or the prompts.
- For the server: whether it listens only on this machine, whether it uses a token, keeps a
  limited history or has a default model, and each registered pipeline's operator counts.
  Never the address or the pipeline's code.
- For sinks: how many of each kind (`otlp`, or `custom` for your own), whether they run on a
  server, and when they close, how many rows they wrote and how many writes failed. Never the
  endpoint, headers, column names or error messages.
- A random install id, kept in `~/.config/tracepress/telemetry.json`. It isn't derived from
  your machine; delete the file to reset it.

Person profiles and GeoIP lookups are turned off for every event.

PostHog sees your IP address as part of each request. Every event sets `$ip` to `127.0.0.1`,
so the IP address of the request that uploads an event is not recorded with the event.

## What is never sent

Your data, prompts, signatures, instructions, column or task names, file paths, hostnames,
API keys, error messages and costs.

## Turning it off

Any one of these turns it off:
- `TRACEPRESS_TELEMETRY=0`
- `DO_NOT_TRACK=1`
- `tp.configure(telemetry=False)`

It's also off in CI and under pytest.

To see exactly what would be sent, without sending anything, set
`TRACEPRESS_TELEMETRY=debug`.

## Next steps

- [Quickstart](/quickstart): run your first pipeline.
- [Models](/guides/models): see what runs cost with `tp.last_run()`.
