"""DSPy 3.5 RLM and tool histories saved with result.history.model_dump_json()."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterable
from pathlib import Path

from dspy.adapters.types.base_type import CUSTOM_TYPE_START_IDENTIFIER
from dspy.primitives.repl_types import REPLEntry, is_repl_event, split_repl_event

from ..rows import Closed, Event, Row, RowAdded
from ..schema import Schema
from .base import IMAGE_PLACEHOLDER, STEP_COLUMNS, TOOL_CALL_COLUMNS, Source, emit_step_events, find_files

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


def _rlm_step(message: dict) -> dict:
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
        "kind": "entry" if executed else "extract_fallback",
        "iteration": iteration,
        "variables_info": variables,
        "inputs": inputs,
        "outputs": outputs,
        "code": entry.code if executed else None,
        "message": entry.code if executed else json.dumps(outputs, ensure_ascii=False),
        "reasoning": entry.reasoning if executed else None,
        "observation": entry.output if executed else None,
    }


def _tool_calls(group: dict) -> list[dict]:
    """Keep request order and match results within this turn only."""
    requests = group["tool_calls"]
    wrapper = group.get("tool_call_results")
    results = [] if wrapper is None else wrapper["tool_call_results"]
    if not isinstance(requests, list) or not isinstance(results, list):
        raise TypeError("expected tool requests and optional results")

    calls = []
    by_id = {}
    without_id = {}
    for request in requests:
        if not isinstance(request, dict):
            raise TypeError("expected a tool request object")
        ident, name, args = request.get("id"), request["name"], request["args"]
        if not isinstance(name, str) or not name or not isinstance(args, dict):
            raise ValueError("invalid tool request")
        call = {"id": ident, "name": name, "arguments": args, "result": None, "is_error": None}
        calls.append(call)
        if ident is None:
            without_id.setdefault(name, []).append(call)
        else:
            if not isinstance(ident, str) or not ident or ident in by_id:
                raise ValueError("invalid or duplicate tool request ID")
            by_id[ident] = call

    for result in results:
        if not isinstance(result, dict):
            raise TypeError("expected a tool result object")
        ident, name = result.get("call_id"), result["name"]
        if ident is None:
            # DSPy's ToolCallResults helper preserves null IDs. Never guess by position.
            candidates = without_id.get(name, [])
            if len(candidates) != 1:
                raise ValueError("unmatched or ambiguous tool result without ID")
            call = candidates[0]
        else:
            call = by_id.get(ident)
            if call is None or call["name"] != name:
                raise ValueError("tool result does not match request")
        if call["is_error"] is not None:
            raise ValueError("duplicate tool result")
        if not isinstance(result["is_error"], bool):
            raise TypeError("invalid tool error flag")
        call.update(result=result["value"], is_error=result["is_error"])
    return calls


def _tool_step(message: dict, field: str) -> dict:
    calls = _tool_calls(message[field])
    fields = {k: v for k, v in message.items() if k != field}
    inputs, outputs = {}, {}
    budget = thought = None
    if field == "tool_calls" and "turn_budget" in fields:
        # ReAct saves the last successful submit and copies its outputs onto the message.
        submitted = next((c["result"] for c in reversed(calls) if c["name"] == "submit" and c["is_error"] is False), {})
        marker = fields["turn_budget"]
        budgeted = isinstance(marker, str) and re.match(r"Turn \d+ of \d+ \(|No turns remain\. Call `submit`", marker)
        # A signature output can overwrite the budget or thought. Read outputs first.
        if budgeted or (isinstance(submitted, dict) and "turn_budget" in submitted):
            if not isinstance(submitted, dict):
                raise ValueError("invalid ReAct submission")
            inputs = fields.copy()
            outputs = {key: inputs.pop(key) for key in submitted if key in inputs}
            # Compare JSON types too: Python considers False and 0 equal.
            if json.dumps(outputs, sort_keys=True) != json.dumps(submitted, sort_keys=True):
                raise ValueError("inconsistent ReAct submission")
            budget = inputs.pop("turn_budget", None)
            thought = inputs.pop("next_thought", None)
            if thought is not None and not isinstance(thought, str):
                raise TypeError("invalid next_thought")
    return {
        "kind": "tools",
        "fields": fields,
        "inputs": inputs,
        "outputs": outputs,
        "turn_budget": budget,
        "reasoning": thought,
        "tool_calls": calls,
        "message": json.dumps(outputs, ensure_ascii=False) if outputs else None,
    }


def _step(message: dict) -> dict:
    # RLM signature inputs can themselves contain serialized ToolCalls.
    if is_repl_event(message):
        fields = _rlm_step(message)
    else:
        groups = [k for k, v in message.items() if isinstance(v, dict) and "tool_calls" in v]
        if len(groups) != 1:
            raise ValueError("expected exactly one DSPy ToolCalls field")
        fields = _tool_step(message, groups[0])
    return {
        **dict.fromkeys(STEP_COLUMNS),
        "source": "agent",
        "is_sidechain": False,
        "tool_calls": [],
        "iteration": None,
        "variables_info": None,
        "code": None,
        "turn_budget": None,
        "fields": {},
        **fields,
    }


def _load_steps(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
        history = _clean_content(json.loads(text))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid DSPy history JSON: {exc}") from exc
    messages = history.get("messages") if isinstance(history, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}: expected a DSPy RLM, tool or ReAct history with a non-empty messages list")
    steps = []
    for i, message in enumerate(messages, 1):
        try:
            if not isinstance(message, dict):
                raise TypeError("expected a message object")
            step = _step(message)
            if steps and (step["kind"] == "tools") != (steps[0]["kind"] == "tools"):
                raise ValueError("mixed RLM and tool messages")
            steps.append(step)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid DSPy history event at message {i}") from exc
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
                    "turn_budget": str,
                    "fields": dict,
                    "variables_info": list,
                    "inputs": dict,
                    "outputs": dict,
                    "code": str,
                },
            ),
            "tool_calls": Schema(
                (*self.levels, "call"), {**TOOL_CALL_COLUMNS, "call_id": str, "result": object, "is_error": bool}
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
                for event in emit_step_events(
                    key, steps, table, call_extra=lambda _, call: {"call_id": call["id"], "is_error": call["is_error"]}
                ):
                    yield event
            yield Closed(key)


def read_dspy(path: str | Path | Iterable[str | Path]) -> DSPySource:
    """Read DSPy RLM, tool or ReAct history JSON from a file, directory (recursive), glob or list of files."""
    paths = sorted(set(find_files(path, "*.json")))
    for file in paths:
        if not file.is_file():
            raise FileNotFoundError(f"not a DSPy history file: {file}")
    if not paths:
        raise FileNotFoundError(f"no DSPy history files found at {path}")
    return DSPySource(paths)
