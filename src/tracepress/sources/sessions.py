"""Shared pieces for local coding-agent session logs (Claude Code, Codex).

Both are one `.jsonl` file per session, so both sources have the same shape:
project > session > step (> call), where the project is the session's working directory.
"""

from __future__ import annotations

import asyncio
import json
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ..rows import Closed, Event, Key, Row, RowAdded
from ..schema import Schema
from .base import (
    STEP_COLUMNS,
    STEP_RECORD,
    TOOL_CALL_COLUMNS,
    Source,
    emit_step_events,
)

SESSION_STEP_COLUMNS = {**STEP_COLUMNS, "agent_id": str}  # agent_id: the subagent, None on the main thread
SESSION_CALL_COLUMNS = {**TOOL_CALL_COLUMNS, "is_error": bool, "agent_id": str}


@dataclass
class SessionFile:
    path: Path
    project: str
    session: str
    extra: list[Path] = field(default_factory=list)  # e.g. subagent transcripts

    @property
    def key(self) -> Key:
        return (("project", self.project), ("session", self.session))


@dataclass
class Parsed:
    values: dict[str, Any]
    steps: list[dict[str, Any]]  # step columns; tool_calls as [{id, name, arguments, result, is_error}]


def read_lines(path: Path) -> Iterator[dict]:
    """Every JSON object in a .jsonl file. A torn last line (a live session) is skipped."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                yield data


def select(files: list[SessionFile], project: str | None, limit: int | None) -> list[SessionFile]:
    """Keep sessions whose project contains `project`, then the `limit` most recent."""
    if project:
        files = [f for f in files if project.lower() in f.project.lower()]
    if limit is not None:
        files = sorted(files, key=lambda f: f.path.stat().st_mtime, reverse=True)[:limit]
    return sorted(files, key=lambda f: (f.project, f.session))


class SessionSource(Source):
    """One row per session, its steps, and their tool calls. Subclasses parse one session."""

    levels = ("project", "session", "step")
    session_columns: ClassVar[dict[str, Any]] = {}
    step_columns: ClassVar[dict[str, Any]] = SESSION_STEP_COLUMNS

    def __init__(self, files: list[SessionFile]):
        self.files = files
        self._parsed: dict[Path, Parsed] = {}
        self._inflight: dict[tuple[asyncio.AbstractEventLoop, Path], asyncio.Task[Parsed]] = {}

    def tables(self) -> dict[str, Schema]:
        return {
            "sessions": Schema(self.levels[:2], dict(self.session_columns)),
            "steps": Schema(self.levels, dict(self.step_columns), {}, STEP_RECORD),
            "tool_calls": Schema((*self.levels, "call"), dict(SESSION_CALL_COLUMNS)),
        }

    @abstractmethod
    def parse(self, file: SessionFile) -> Parsed: ...

    async def prepare(self) -> None:
        """Work across all sessions, done once before any of them is parsed."""

    async def _load(self, file: SessionFile) -> Parsed:
        if file.path in self._parsed:
            return self._parsed[file.path]
        key = (asyncio.get_running_loop(), file.path)
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(asyncio.to_thread(self.parse, file))
            self._inflight[key] = task
        try:
            parsed = await asyncio.shield(task)
        finally:
            self._inflight.pop(key, None)
        self._parsed[file.path] = parsed
        return parsed

    async def events(self, table: str) -> AsyncIterator[Event]:
        await self.prepare()
        by_project: dict[str, list[SessionFile]] = {}
        for file in self.files:
            by_project.setdefault(file.project, []).append(file)
        for project, files in sorted(by_project.items()):
            for file in files:
                parsed = await self._load(file)
                for event in session_events(file.key, parsed, table):
                    yield event
                yield Closed(file.key)
            yield Closed((("project", project),))


def session_events(prefix: Key, parsed: Parsed, table: str) -> Iterable[Event]:
    if table == "sessions":
        yield RowAdded(Row(prefix, parsed.values))
        return
    yield from emit_step_events(
        prefix,
        parsed.steps,
        table,
        call_extra=lambda step, call: {"is_error": call.get("is_error"), "agent_id": step["agent_id"]},
    )


def new_step(source: str, timestamp: str | None, agent_id: str | None = None, **values) -> dict[str, Any]:
    return {
        "source": source,
        "message": None,
        "reasoning": None,
        "tool_calls": [],
        "observation": None,
        "model_name": None,
        "timestamp": timestamp,
        "metrics": None,
        "is_sidechain": agent_id is not None,
        "agent_id": agent_id,
        **values,
    }


def join(parts: Iterable[str | None]) -> str | None:
    parts = [p for p in parts if p]
    return "\n\n".join(parts) or None


def first_prompt(steps: list[dict]) -> str | None:
    return next((s["message"] for s in steps if s["source"] == "user" and not s["is_sidechain"] and s["message"]), None)


def read_head(path: Path, wanted: Iterable[str], max_lines: int = 200) -> dict[str, Any]:
    """Scan the start of a file for the first value of each wanted top-level field."""
    wanted, found = set(wanted), {}
    for i, data in enumerate(read_lines(path)):
        for name in wanted - found.keys():
            if data.get(name):
                found[name] = data[name]
        if found.keys() >= wanted or i >= max_lines:
            break
    return found
