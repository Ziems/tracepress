"""DSPy 3.5 RLM histories saved with result.history.model_dump_json()."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterable
from pathlib import Path

from dspy.adapters.types.base_type import CUSTOM_TYPE_START_IDENTIFIER
from dspy.primitives.repl_types import REPLEntry, split_repl_event

from ..rows import Closed, Event, Row, RowAdded
from ..schema import Schema
from .base import IMAGE_PLACEHOLDER, STEP_COLUMNS, Source, find_files

_INLINE_MEDIA = re.compile(r"data:[\w.+/-]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)


def _clean_content(value):
    """Keep structured DSPy fields intact, including lists of typed values."""
    if isinstance(value, dict):
        return {key: _clean_content(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_content(item) for item in value]
    if isinstance(value, str):
        if CUSTOM_TYPE_START_IDENTIFIER + '[{"type": "image"' in value:
            return IMAGE_PLACEHOLDER
        return _INLINE_MEDIA.sub("[media omitted]", value)
    return value


def _step(message: dict) -> dict:
    # DSPy uses field order around repl_entry to distinguish signature inputs from outputs.
    inputs, entry, outputs = split_repl_event(message)
    if "iteration" in outputs or "variables_info" in outputs:
        raise ValueError("preserve DSPy's key order: metadata must precede repl_entry")
    iteration = inputs.pop("iteration", None)
    variables = inputs.pop("variables_info", None)
    if iteration is not None and not isinstance(iteration, str):
        raise ValueError("invalid iteration label")
    if variables is not None and not isinstance(variables, list):
        raise ValueError("invalid variable descriptions")
    executed = isinstance(entry, REPLEntry)
    return {
        **dict.fromkeys(STEP_COLUMNS),
        "source": "agent",
        "kind": "entry" if executed else "extract_fallback",
        "iteration": iteration,
        "variables_info": variables,
        "inputs": inputs,
        "outputs": outputs,
        "code": entry.code if executed else None,
        "message": entry.code if executed else json.dumps(outputs, ensure_ascii=False),
        "reasoning": entry.reasoning if executed else None,
        "observation": entry.output if executed else None,
        "tool_calls": [],
        "is_sidechain": False,
    }


def _load_steps(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
        history = _clean_content(json.loads(text))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid DSPy history JSON: {exc}") from exc
    messages = history.get("messages") if isinstance(history, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}: expected a DSPy RLM history with a non-empty messages list")
    steps = []
    for i, message in enumerate(messages, 1):
        try:
            if not isinstance(message, dict):
                raise TypeError("expected a message object")
            steps.append(_step(message))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid DSPy RLM event at message {i}") from exc
    return steps


class DSPySource(Source):
    """One history per file. Continued conversations can restart the iteration counter."""

    levels = ("history", "step")

    def __init__(self, paths: list[Path]):
        self.paths = paths
        self._parsed: dict[Path, list[dict]] = {}
        self._inflight: dict[tuple[asyncio.AbstractEventLoop, Path], asyncio.Task[list[dict]]] = {}

    async def _load(self, path: Path) -> list[dict]:
        """Share a parse when histories and steps consume the same file concurrently."""
        if path in self._parsed:
            return self._parsed[path]
        key = (asyncio.get_running_loop(), path)
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.create_task(asyncio.to_thread(_load_steps, path))
            self._inflight[key] = task
        try:
            steps = await asyncio.shield(task)
        finally:
            self._inflight.pop(key, None)
        self._parsed[path] = steps
        return steps

    def tables(self) -> dict[str, Schema]:
        return {
            "histories": Schema(("history",), {"n_steps": int, "n_executions": int, "outputs": dict}),
            "steps": Schema(
                self.levels,
                {
                    **STEP_COLUMNS,
                    "kind": str,
                    "iteration": str,
                    "variables_info": list,
                    "inputs": dict,
                    "outputs": dict,
                    "code": str,
                },
            ),
        }

    async def events(self, table: str) -> AsyncIterator[Event]:
        for path in self.paths:
            key = (("history", str(path)),)
            steps = await self._load(path)
            if table == "histories":
                yield RowAdded(
                    Row(
                        key,
                        {
                            "n_steps": len(steps),
                            "n_executions": sum(s["kind"] == "entry" for s in steps),
                            "outputs": steps[-1]["outputs"],
                        },
                    )
                )
            else:
                for i, step in enumerate(steps, 1):
                    yield RowAdded(Row((*key, ("step", i)), step))
            yield Closed(key)


def read_dspy(path: str | Path | Iterable[str | Path]) -> DSPySource:
    """Read DSPy RLM history JSON from a file, directory (recursive), glob or list of files."""
    paths = sorted(set(find_files(path, "*.json")))
    for file in paths:
        if not file.is_file():
            raise FileNotFoundError(f"not a DSPy history file: {file}")
    if not paths:
        raise FileNotFoundError(f"no DSPy history files found at {path}")
    return DSPySource(paths)
