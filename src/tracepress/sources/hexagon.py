"""A bounded view of Hexagon external runs, including runs still in progress."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Protocol

from ..rows import Closed, Event, Row, RowAdded
from ..schema import Schema
from .base import STEP_COLUMNS, Source

# Applications supply their own event names and payloads. Only expose structural labels.
_KINDS = {
    "run.started",
    "run.completed",
    "run.failed",
    "run.cancelled",
    "agent.claimed",
    "agent.started",
    "agent.session",
    "agent.tool_call",
    "agent.tool_result",
    "agent.done",
    "agent.progress",
    "agent.error",
    "agent.result",
    "runner.queued",
    "runner.review",
    "runner.running",
    "runner.succeeded",
    "runner.failed",
    "runner.cancelled",
    "runner.rejected",
    "runner.abandoned",
}


class _Client(Protocol):
    def external_run(self, run_id: str) -> dict: ...
    def external_events(self, run_id: str, *, after: str) -> dict: ...


@dataclass(frozen=True)
class _Run:
    id: str
    state: str
    last: int
    started_at: str


class HexagonSource(Source):
    levels = ("run", "step")

    def __init__(self, client: _Client, runs: list[_Run]):
        self.client = client
        self._runs = runs

    def tables(self) -> dict[str, Schema]:
        return {
            "runs": Schema(("run",), {"state": str, "n_steps": int, "started_at": str}),
            "steps": Schema(self.levels, {**STEP_COLUMNS, "kind": str}),
        }

    async def _steps(self, run: _Run) -> AsyncIterator[RowAdded]:
        cursor = 0
        while cursor < run.last:
            page = await asyncio.to_thread(self.client.external_events, run.id, after=str(cursor))
            if not page["events"]:
                raise ValueError(f"Missing Hexagon event {cursor + 1}")
            for event in page["events"]:
                if event["id"] != str(cursor + 1):
                    raise ValueError(f"Expected Hexagon event {cursor + 1}")
                cursor += 1
                kind = event["type"] if event["type"] in _KINDS else "custom"
                values = {
                    **dict.fromkeys(STEP_COLUMNS),
                    "kind": kind,
                    "message": kind,
                    "source": "agent" if kind.startswith("agent.") else "system",
                    "timestamp": event["created_at"],
                    "tool_calls": [],
                }
                yield RowAdded(Row((("run", run.id), ("step", cursor)), values))
                if cursor == run.last:
                    break

    async def events(self, table: str) -> AsyncIterator[Event]:
        for run in self._runs:
            key = (("run", run.id),)
            if table == "runs":
                yield RowAdded(Row(key, {"state": run.state, "n_steps": run.last, "started_at": run.started_at}))
            else:
                async for step in self._steps(run):
                    yield step
            yield Closed(key)


def read_hexagon(run_ids: str | Iterable[str], *, client: _Client | None = None) -> HexagonSource:
    """Snapshot the selected runs now. Fetch event headers in pages when reading steps."""
    ids = [run_ids] if isinstance(run_ids, str) else list(dict.fromkeys(run_ids))
    if not ids or not all(ids):
        raise ValueError("Provide at least one nonempty Hexagon run ID")
    if client is None:
        try:
            from hexagon import Hexagon  # ty: ignore[import-not-found]  # optional SDK
        except ImportError as exc:
            raise ImportError("Install the optional hexagon-agent-sdk or pass client= to read Hexagon runs") from exc
        client = Hexagon.local()

    # Capture the upper bound once so a later steps query can't outrun the runs table.
    runs = []
    for run_id in ids:
        head = client.external_run(run_id)
        if head["id"] != run_id or int(head["last_id"]) < 1:
            raise ValueError("Invalid Hexagon run header")
        runs.append(_Run(run_id, head["state"], int(head["last_id"]), head["created_at"]))
    return HexagonSource(client, runs)
