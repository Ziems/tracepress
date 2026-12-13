"""The interface every sink implements, and the writer that feeds a pipeline's rows to sinks.

A source puts rows into a pipeline; a sink takes them out to somewhere else: an OpenTelemetry
backend, a database, a chat channel. `table.to(sink)` runs a pipeline into sinks, and
`client.register(name, pipeline, sinks=[...])` keeps a server writing to them.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from typing_extensions import Self

from .. import telemetry
from ..operators import supersedes
from ..rows import Closed, Event, Key, Row, RowAdded, RowUpdated, is_prefix
from ..schema import Schema

log = logging.getLogger("tracepress")


class Sink(ABC):
    """Where a pipeline's rows go. Subclasses implement `write`; the rest is optional.

    A sink gets each row once per new version: with `finals_only` (the default) only final rows,
    otherwise provisional rows from `emit="update"` too, so `write` should upsert by `row.key`.
    """

    finals_only: bool = True
    batch_size: int = 100

    @property
    def kind(self) -> str:
        """A short name for the kind of sink, e.g. "otlp", used in stats and errors."""
        return type(self).__name__.removesuffix("Sink").lower() or "sink"

    async def open(self, schema: Schema, pipeline: str | None) -> None:
        """Called once before the first write. `pipeline` is the registered name, if any."""

    @abstractmethod
    async def write(self, rows: list[Row]) -> None:
        """Write a batch of new or updated rows."""

    async def closed(self, prefix: Key) -> None:
        """No more rows will arrive under `prefix` (e.g. a trace ended). Rows before it are written."""

    async def close(self) -> None:
        """Called once at the end: flush and release what the sink holds."""


class SinkError(RuntimeError):
    """One or more sinks failed while `table.to(...)` ran."""


@dataclass
class _State:
    sink: Sink
    pending: list[Row] = field(default_factory=list)
    seen: dict[Key, Row] = field(default_factory=dict)
    rows: int = 0
    errors: int = 0
    error: str | None = None

    def info(self) -> dict[str, Any]:
        return {"sink": self.sink.kind, "rows": self.rows, "errors": self.errors, "error": self.error}


class SinkWriter:
    """Feeds events to sinks: dedupes, batches by count and time, and isolates failures.

        async with SinkWriter(sinks, schema) as writer:
            async for event in table.events():
                await writer.send(event)

    A sink that raises is logged and counted in `stats()`; the others, and the pipeline, go on.
    """

    def __init__(
        self,
        sinks: list[Sink],
        schema: Schema,
        pipeline: str | None = None,
        batch: int | None = None,
        every: float = 1.0,
    ):
        for sink in sinks:
            if not isinstance(sink, Sink):
                raise TypeError(f"not a sink: {sink!r}; use one from tp.sinks, or subclass tp.Sink")
        self.states = [_State(s) for s in sinks]
        self.schema, self.pipeline = schema, pipeline
        self.batch, self.every = batch, every
        self._lock = asyncio.Lock()
        self._ticker: asyncio.Task | None = None

    async def __aenter__(self) -> Self:
        opened: list[_State] = []
        try:
            for state in self.states:  # a sink that can't open is misconfigured: fail now, not per batch
                await state.sink.open(self.schema, self.pipeline)
                opened.append(state)
        except BaseException:
            for state in opened:
                await self._guard(state, state.sink.close())
            raise
        self._ticker = asyncio.ensure_future(self._tick())
        return self

    async def __aexit__(self, *exc) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
            await asyncio.gather(self._ticker, return_exceptions=True)
        # Shielded, so rows already produced are still written when the run is cancelled.
        await asyncio.shield(self._finish())

    async def _finish(self) -> None:
        await self.flush()
        for state in self.states:
            await self._guard(state, state.sink.close())
        telemetry.report_sinks_closed(self.states)

    async def send(self, event: Event) -> None:
        if isinstance(event, Closed):
            await self.flush()
            for state in self.states:
                for key in [k for k in state.seen if is_prefix(event.prefix, k)]:
                    del state.seen[key]
                await self._guard(state, state.sink.closed(event.prefix))
            return
        if not isinstance(event, (RowAdded, RowUpdated)):
            return
        row, full = event.row, False
        for state in self.states:
            if state.sink.finals_only and not row.final:
                continue
            if not supersedes(row, state.seen.get(row.key)):
                continue
            state.seen[row.key] = row
            state.pending.append(row)
            limit = self.batch if self.batch is not None else state.sink.batch_size
            full = full or len(state.pending) >= limit
        if full:
            await self.flush()

    async def flush(self) -> None:
        async with self._lock:
            for state in self.states:
                if not state.pending:
                    continue
                rows, state.pending = state.pending, []
                if await self._guard(state, state.sink.write(rows)):
                    state.rows += len(rows)

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(self.every)
            await self.flush()

    async def _guard(self, state: _State, call) -> bool:
        try:
            await call
            return True
        except Exception as e:  # noqa: BLE001 - a sink's failure is its own
            log.warning("sink %s failed: %r", state.sink.kind, e)
            state.errors += 1
            state.error = repr(e)
            return False

    def stats(self) -> list[dict[str, Any]]:
        """Per sink: its kind, rows written, failed calls and the last error."""
        return [s.info() for s in self.states]

    def raise_errors(self) -> None:
        failed = [s for s in self.states if s.errors]
        if failed:
            detail = "; ".join(f"{s.sink.kind}: {s.errors} failed call(s), last {s.error}" for s in failed)
            raise SinkError(detail)
