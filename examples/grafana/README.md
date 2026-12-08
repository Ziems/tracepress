# TracePress → Grafana

TracePress results in Grafana, next to the agent traces they're about. A `tracepress serve`
pipeline writes each result through an OTLP sink:

- a span in **Tempo**, inside the agent's own trace,
- a log record in **Loki**, with the result's fields and a link to that trace.

```bash
cd examples/grafana
docker compose up -d --build                 # Grafana + Tempo + Loki + collector, and a TracePress server
cd ../..
uv run python examples/grafana/demo.py       # fake agent traces in, results out
```

The demo plays about three minutes of agent runs: three models, five tasks, some runs that loop
or fail. Open http://localhost:3000/d/tracepress while it runs. The **TracePress results** dashboard
fills in live:

- **At a glance**: runs evaluated, healthy rate, looping and failed counts, average score with
  its trend, and tool errors in the agents' own traces.
- **Verdicts**: verdicts over time as stacked bars, and the overall mix.
- **Where it goes wrong**: healthy rate by model, problems by task, the most common reasons.
- **The agents themselves**: tool calls per minute, LLM latency by model (p50/p95) and tool error
  rates. These come from Tempo's span metrics on the agents' traces, not from TracePress, so you
  see behaviour and verdicts side by side.
- **Every result**: a filterable table, plus the problem runs in Tempo. Open one to see the agent's
  spans with the `evaluate trace-health` span inside.

The Evaluation and Model dropdowns filter the TracePress panels. The panels read Loki and Tempo through
Grafana's built-in datasources; no plugins are needed.

The demo's `trace-health` pipeline is plain Python, so it needs no API key. Set
`OPENROUTER_API_KEY` before `docker compose up` to also run `stuck-monitor`, an LM fold that
reviews each trace step by step.

The part that matters is a few lines in [demo.py](demo.py):

```python
sink = tp.sinks.otlp("http://lgtm:4318", score="score", label="verdict", explanation="why")
client.register(name="trace-health", pipeline=checked, sinks=[sink])
```

The server sends the results, so the sink's address is as the server sees it: `lgtm` on the compose
network. For your own Grafana, point the sink at Alloy or an OpenTelemetry Collector. For Grafana
Cloud, use its OTLP endpoint with an `Authorization` header.

`docker compose down` stops it all.
