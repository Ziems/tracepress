---
name: tracepress-add-sink
description: Add support for a new destination to TracePress by writing a sink (e.g. Grafana, Datadog, Langfuse, Phoenix, Slack, webhooks, Postgres, SQLite, or a custom export target). Use when asked to export pipeline results to a backend TracePress doesn't have a built-in sink for yet, or to add a new `tp.sinks.*` helper.
---

# Writing a TracePress sink

A sink takes rows produced by a pipeline and sends them to an external system (`table.to(sink)`,
`tp.to({a: sink_a, b: sink_b})`, or `client.register(..., sinks=[sink])`). `SinkWriter` handles
deduping, batching by count and time, error isolation, and clean flushing on shutdown.

Existing files to copy from:
- `src/tracepress/sinks/base.py`: the `Sink` base class, `SinkWriter`, and `SinkError`
- `src/tracepress/sinks/otlp.py`: `OTLPSink` and `tp.sinks.otlp(...)` — HTTP batching, retries,
  `__getstate__` for server pickling, column validation in `open()`, and `updates=True` support

## When to use

- Exporting TracePress results to a new observability backend, database, alerting channel, or file format.
- Adding a convenience preset (`tp.sinks.grafana(...)`, `tp.sinks.datadog(...)`, `tp.sinks.langfuse(...)`)
  for a backend that already accepts OTLP/HTTP.

## Steps

1. **Decide: OTLP preset vs. custom `Sink` subclass.**
   - If the destination accepts OTLP/HTTP (Grafana Cloud/Alloy, Datadog OTLP ingest, Langfuse,
     Phoenix, Honeycomb, etc.), write a thin factory function returning a configured `OTLPSink`
     (setting its endpoint, env-var defaults, auth headers, and signal defaults) instead of
     duplicating OTLP encoding and HTTP retry logic.
   - Otherwise (Slack, PagerDuty, webhooks, Postgres/SQLite, Parquet/JSONL, Datadog's native
     LLM Observability API, etc.), subclass `tp.Sink`.

2. **Choose delivery semantics.**
   - **`finals_only`** (default `True`): only final rows reach `write()`. Set `finals_only = False`
     (or accept an `updates: bool = False` option) if the destination can upsert provisional rows
     from `emit="update"` by `row.key` and `row.version`.
   - **`batch_size`** (default `100`): how many rows `SinkWriter` buffers before flushing
     immediately (in addition to its 1-second timer). Set `batch_size = 1` for alerting sinks
     (Slack, webhooks, paging) so alerts fire right away; keep `100` (or tune it) for bulk
     destinations (databases, OTLP, warehouses).
   - **`kind` property**: defaults to the class name minus `"Sink"`, lowercased (e.g. `SlackSink`
     → `"slack"`). Override if you want a specific name in stats and errors.

3. **Implement the sink.**

   ```python
   from __future__ import annotations

   import asyncio
   import os
   from typing import Any

   from tracepress.rows import Key, Row, json_safe
   from tracepress.schema import Schema
   from tracepress.sinks.base import Sink


   class MySink(Sink):
       batch_size = 100  # set 1 for immediate alerting sinks

       def __init__(self, endpoint: str | None = None, *, column: str | None = None, timeout: float = 10.0):
           self.endpoint = endpoint or os.environ.get("MY_SINK_ENDPOINT")
           if not self.endpoint:
               raise ValueError("my sink: pass endpoint or set MY_SINK_ENDPOINT")
           self.column = column
           self.timeout = timeout
           self._session = None

       def __getstate__(self) -> dict[str, Any]:
           # Registered pipelines pickle their sinks to ship them to `tracepress serve`;
           # never pickle open network sessions, pools or file handles.
           return {**self.__dict__, "_session": None}

       async def open(self, schema: Schema, pipeline: str | None) -> None:
           import aiohttp

           if self.column:
               schema.require([self.column], "my sink")  # fail fast before any LM calls
           self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))

       async def write(self, rows: list[Row]) -> None:
           if self._session is None:
               raise RuntimeError("my sink: write() before open()")
           payload = [{"key": dict(r.key), "values": json_safe(r.values)} for r in rows]
           async with self._session.post(self.endpoint, json=payload) as resp:
               if resp.status >= 300:
                   raise RuntimeError(f"{self.endpoint} said {resp.status}: {(await resp.text())[:300]}")

       async def closed(self, prefix: Key) -> None:
           """Optional: called after every row under `prefix` has been written."""

       async def close(self) -> None:
           if self._session is not None:
               await self._session.close()
               self._session = None
   ```

   **Sink rules:**
   - **Validate config and columns early.** Validate required options in `__init__`, and call
     `schema.require(...)` in `open()` so misconfiguration fails before the pipeline runs.
   - **Never block the event loop.** Use `aiohttp` (already a core dependency) for HTTP, or
     `await asyncio.to_thread(...)` for blocking drivers/file I/O.
   - **Keep sinks picklable.** Pipelines sent to `client.register(..., sinks=[...])` are
     cloudpickled; allocate network sessions/DB pools in `open()`, close them in `close()`, and
     clear live handles in `__getstate__`.
   - **Use `json_safe(row.values)`** from `tracepress.rows` when serializing rows so Pydantic
     outputs and non-JSON types serialize cleanly.
   - **Retry transient errors, fail fast on 4xx.** Follow `OTLPSink._post` (retry 408/429/5xx and
     network timeouts with backoff; raise immediately on 4xx). `SinkWriter` isolates per-batch
     failures so one broken sink never stops other sinks or the pipeline.

4. **Expose a factory function.** Put the sink in `src/tracepress/sinks/<name>.py` with a lowercase
   factory function (e.g. `def my_sink(...) -> MySink:`), export both from
   `src/tracepress/sinks/__init__.py`, and if it is a new built-in `Sink` subclass, add its class
   name to `SINKS` in `src/tracepress/telemetry.py`.

5. **Test it.** Copy patterns from `tests/test_sinks.py`:
   - spin up a tiny local `aiohttp.web` server (or temp DB/file in `tmp_path`) — never hit real
     external services in tests
   - test `table.to(sink)` and `tp.to({a: sink})`, schema column validation in `open()`,
     `finals_only` / `updates=True` behavior, retry/error handling, and `cloudpickle` round-trip
     with `serve_in_thread()` (`client.register(..., sinks=[sink])`)
   - run `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`, and `uv run ty check`

6. **Document it.** Add the new `tp.sinks.<name>` entry to `docs/reference/python.mdx` and an
   example in `docs/guides/sinks.mdx`.
