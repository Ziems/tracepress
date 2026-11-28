"""Read agent runs from the T3 Code orchestration SQLite projections."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

from ..rows import Closed, Event, Key, Row, RowAdded
from ..schema import Schema
from .atif import IMAGE_PLACEHOLDER, STEP_RECORD, clean_content
from .base import Adapter
from .sessions import SESSION_CALL_COLUMNS, SESSION_STEP_COLUMNS, Parsed, new_step, seconds, session_events

_RUNS = "orchestration_v2_projection_runs"
_MESSAGES = "orchestration_v2_projection_messages"
_ITEMS = "orchestration_v2_projection_turn_items"
_RUN_COLUMNS = {
    "run_ordinal": int,
    "agent": str,
    "model": str,
    "status": str,
    "succeeded": bool,
    "prompt": str,
    "error": str,
    "requested_at": str,
    "started_at": str,
    "finished_at": str,
    "duration_s": float,
}
_STEP_COLUMNS = {
    **SESSION_STEP_COLUMNS,
    "agent": str,
    "item_id": str,
    "item_type": str,
    "item_status": str,
    "error": str,
}
_MESSAGE_SOURCES = {"user_message": "user", "assistant_message": "agent"}
_TOOL_FIELDS = {
    "command_execution": (("input",), "output"),
    "dynamic_tool": (("input",), "output"),
    "file_change": (("changes",), "diffStr"),
    "file_search": (("pattern",), None),
    "subagent": (("prompt", "childThreadId"), "result"),
    "web_search": (("patterns",), None),
}
_STEP_TYPES = (*_MESSAGE_SOURCES, *_TOOL_FIELDS, "reasoning", "error")
_STEP_PARAMS = ", ".join("?" for _ in _STEP_TYPES)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _without_images(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("type") in ("image", "image_url", "input_image", "output_image"):
            return IMAGE_PLACEHOLDER
        return {key: _without_images(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_without_images(child) for child in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        return IMAGE_PLACEHOLDER
    return value


def _result_text(value: Any) -> str | None:
    value = clean_content(_without_images(value))
    return value if value is None or isinstance(value, str) else json.dumps(value)


def _failure_text(payload: dict) -> str | None:
    return (payload.get("failure") or {}).get("message") or payload.get("title")


def _tool_call(item: sqlite3.Row, payload: dict) -> dict:
    fields, result_field = _TOOL_FIELDS[item["type"]]
    arguments = {field: payload[field] for field in fields if field in payload}
    if isinstance(arguments.get("input"), dict):
        arguments = arguments["input"]
    exit_code = payload.get("exitCode")
    return {
        "id": item["turn_item_id"],
        "name": payload.get("toolName") or item["type"],
        "arguments": _without_images(arguments),
        "result": _result_text(payload.get(result_field)),
        "is_error": item["status"] == "failed" or (exit_code is not None and exit_code != 0),
    }


def _item_step(item: sqlite3.Row, payload: dict, carried: dict) -> dict:
    kind = item["type"]
    timestamp = payload.get("startedAt") or item["updated_at"]
    step = new_step(
        _MESSAGE_SOURCES.get(kind, "system" if kind == "error" else "agent"),
        timestamp,
        **carried,
        item_id=item["turn_item_id"],
        item_type=kind,
        item_status=item["status"],
        error=None,
    )
    if kind in _MESSAGE_SOURCES:
        step["message"] = clean_content(_without_images(payload.get("text")))
    elif kind == "reasoning":
        step["reasoning"] = payload.get("text")
    elif kind == "error":
        step["error"] = step["observation"] = _failure_text(payload)
    else:
        step["tool_calls"] = [_tool_call(item, payload)]
    return step


class T3Adapter(Adapter):
    """T3 Code runs, their ordered turn items, and tool calls."""

    levels = ("thread", "run", "step")

    def __init__(self, path: Path, thread_id: str | None):
        self.path = path
        self.thread_id = thread_id

    def tables(self) -> dict[str, Schema]:
        return {
            "runs": Schema(self.levels[:2], dict(_RUN_COLUMNS)),
            "steps": Schema(self.levels, dict(_STEP_COLUMNS), {}, STEP_RECORD),
            "tool_calls": Schema((*self.levels, "call"), dict(SESSION_CALL_COLUMNS)),
        }

    def _run_ids(self) -> list[tuple[str, str]]:
        where, params = ("", ()) if self.thread_id is None else ("WHERE thread_id = ?", (self.thread_id,))
        with closing(_connect(self.path)) as db:
            return [
                (row["thread_id"], row["run_id"])
                for row in db.execute(
                    f"SELECT thread_id, run_id FROM {_RUNS} {where} ORDER BY thread_id, ordinal", params
                )
            ]

    def _read_run(self, run_id: str, include_steps: bool) -> Parsed | None:
        with closing(_connect(self.path)) as db:
            db.execute("BEGIN")
            run = db.execute(f"SELECT * FROM {_RUNS} WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                return None
            payload = json.loads(run["payload_json"])
            prompt_id = payload.get("userMessageId")
            prompt_row = db.execute(
                f"SELECT created_at, payload_json FROM {_MESSAGES} WHERE message_id = ?", (prompt_id,)
            ).fetchone()
            prompt = (
                clean_content(_without_images(json.loads(prompt_row["payload_json"]).get("text")))
                if prompt_row
                else None
            )
            model = (payload.get("modelSelection") or {}).get("model")
            started_at = payload.get("startedAt")
            status = run["status"]
            values = {
                "run_ordinal": run["ordinal"],
                "agent": run["provider"],
                "model": model,
                "status": status,
                "succeeded": (
                    status == "completed"
                    if status in ("completed", "failed", "cancelled", "interrupted", "rolled_back")
                    else None
                ),
                "prompt": prompt,
                "error": None,
                "requested_at": run["requested_at"],
                "started_at": started_at,
                "finished_at": run["completed_at"],
                "duration_s": seconds(started_at, run["completed_at"]),
            }
            steps = []
            if include_steps:
                carried = {"agent": run["provider"], "model_name": model}
                found_prompt = False
                items = db.execute(
                    f"""SELECT turn_item_id, type, status, updated_at, payload_json FROM {_ITEMS}
                        WHERE run_id = ? AND type IN ({_STEP_PARAMS})
                        ORDER BY ordinal, turn_item_id""",
                    (run_id, *_STEP_TYPES),
                )
                for item in items:
                    item_payload = json.loads(item["payload_json"])
                    if item["type"] == "user_message" and item_payload.get("messageId") == prompt_id:
                        found_prompt = True
                    steps.append(_item_step(item, item_payload, carried))
                if not found_prompt and prompt is not None:
                    steps.insert(
                        0,
                        new_step(
                            "user",
                            prompt_row["created_at"],
                            **carried,
                            message=prompt,
                            item_id=None,
                            item_type="user_message",
                            item_status=None,
                            error=None,
                        ),
                    )
            else:
                error = db.execute(
                    f"""SELECT payload_json FROM {_ITEMS}
                        WHERE thread_id = ? AND run_id = ? AND type = 'error' AND status = 'failed'
                        ORDER BY updated_at DESC, ordinal DESC, turn_item_id DESC LIMIT 1""",
                    (run["thread_id"], run_id),
                ).fetchone()
                if error is not None:
                    values["error"] = _failure_text(json.loads(error["payload_json"]))
            return Parsed(values, steps)

    async def events(self, table: str) -> AsyncIterator[Event]:
        run_ids = await asyncio.to_thread(self._run_ids)
        for thread_id, thread_runs in groupby(run_ids, key=itemgetter(0)):
            thread_key: Key = (("thread", thread_id),)
            for _, run_id in thread_runs:
                run_key: Key = (*thread_key, ("run", run_id))
                parsed = await asyncio.to_thread(self._read_run, run_id, table != "runs")
                if parsed is not None:
                    if table == "runs":
                        yield RowAdded(Row(run_key, parsed.values))
                    else:
                        for event in session_events(run_key, parsed, table):
                            yield event
                yield Closed(run_key)
            yield Closed(thread_key)


def read_t3(path: str | Path | None = None, *, thread_id: str | None = None) -> T3Adapter:
    """Read a T3 Code statev2.sqlite file, optionally restricted to one thread."""
    if path is None:
        path = Path(os.environ.get("T3CODE_HOME") or "~/.t3") / "userdata" / "statev2.sqlite"
    database = Path(path).expanduser().resolve()
    if not database.is_file():
        raise FileNotFoundError(f"No T3 Code database at {database}")
    with closing(_connect(database)) as db:
        tables = {row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not {_RUNS, _MESSAGES, _ITEMS} <= tables:
        raise ValueError(f"{database} does not contain the T3 Code v2 orchestration tables")
    return T3Adapter(database, thread_id)
