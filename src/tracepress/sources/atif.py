"""ATIF (Agent Trajectory Interchange Format) trajectories, as written by Harbor."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any

from ..rows import Closed, Event, Key, Row, RowAdded
from ..schema import Schema
from .base import IMAGE_PLACEHOLDER, STEP_COLUMNS, TOOL_CALL_COLUMNS, Source, find_files


def clean_content(content: Any) -> Any:
    """Drop images; they would swamp the LM context and we don't analyze them yet."""
    if isinstance(content, str):
        return IMAGE_PLACEHOLDER if content.startswith('{"type": "image"') else content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image":
                parts.append(IMAGE_PLACEHOLDER)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            else:
                parts.append(block if isinstance(block, str) else json.dumps(block))
        return "\n".join(parts)
    return content


def _clean_v2_content(content: Any) -> tuple[str | None, str | None]:
    """Split ATIF v2.0 `content` parts into `(message, reasoning)` strings."""
    if not isinstance(content, list):
        cleaned = clean_content(content)
        return (cleaned if isinstance(cleaned, str) else None), None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            if isinstance(block, str) and block:
                text_parts.append(block)
            continue
        btype = block.get("type")
        if btype == "action":
            continue
        if btype == "image":
            text_parts.append(IMAGE_PLACEHOLDER)
        elif btype in ("reasoning", "thinking"):
            txt = block.get("text") or block.get("thinking")
            if isinstance(txt, str) and txt:
                reasoning_parts.append(txt)
        elif isinstance(block.get("text"), str) and block["text"]:
            text_parts.append(block["text"])
    return ("\n".join(text_parts) or None), ("\n".join(reasoning_parts) or None)


def _is_atif_v2_record(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    rtype = record.get("type")
    if rtype == "meta":
        meta = record.get("meta")
        return isinstance(meta, dict) and str(meta.get("schema_version", "")).startswith("ATIF-v2")
    return rtype in ("trajectory", "step") and isinstance(record.get("trajectory_id"), str)


def _assemble_atif_v2(records: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Reassemble ATIF v2.0 record-stream JSONL (`meta`/`trajectory`/`step`) into trajectory dicts.

    Returns `None` when `records` are not ATIF v2.0 stream records so v1.x JSONL passes through unchanged.
    """
    if not any(_is_atif_v2_record(r) for r in records):
        return None

    trajectories: dict[str, dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rtype = rec.get("type")
        tid = rec.get("trajectory_id")
        if not isinstance(tid, str) or not tid:
            continue
        if rtype == "trajectory":
            raw_body = rec.get("trajectory")
            body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
            entry = trajectories.setdefault(tid, {"trajectory_id": tid, "session_id": tid, "steps": []})
            entry.update({k: v for k, v in body.items() if k not in ("steps", "trajectory_id")})
            entry["trajectory_id"] = tid
            entry.setdefault("steps", [])
        elif rtype == "step":
            step = rec.get("step")
            if not isinstance(step, dict):
                continue
            entry = trajectories.setdefault(tid, {"trajectory_id": tid, "session_id": tid, "steps": []})
            entry["steps"].append(step)
    return list(trajectories.values())


def step_rows(trajectory: dict, prefix: Key, carried: dict[str, Any]) -> list[tuple[Row, list[Row]]]:
    """Each step as a row, paired with its tool-call rows (supports ATIF v1.x and ATIF v2.0)."""
    out = []
    for step in trajectory.get("steps", []):
        key = (*prefix, ("step", step["step_id"]))
        calls = []
        if "actions" in step and isinstance(step.get("actions"), list):
            for act in step.get("actions") or []:
                if not isinstance(act, dict):
                    continue
                output_parts = act.get("output")
                result_val = clean_content(output_parts) if output_parts else None
                calls.append(
                    {
                        "id": act.get("action_id"),
                        "name": act.get("name"),
                        "arguments": act.get("arguments"),
                        "result": result_val,
                    }
                )
            unmatched: list[str] = []
        else:
            results = {
                r.get("source_call_id"): clean_content(r.get("content"))
                for r in (step.get("observation") or {}).get("results", [])
            }
            for call in step.get("tool_calls") or []:
                calls.append(
                    {
                        "id": call.get("tool_call_id"),
                        "name": call.get("function_name"),
                        "arguments": call.get("arguments"),
                        "result": results.pop(call.get("tool_call_id"), None),
                    }
                )
            unmatched = [str(v) for v in results.values() if v is not None]

        if step.get("message") is not None or "content" not in step:
            message = clean_content(step.get("message"))
            reasoning = step.get("reasoning_content")
        else:
            message, v2_reasoning = _clean_v2_content(step.get("content"))
            reasoning = step.get("reasoning_content") or v2_reasoning

        values = {
            **carried,
            "source": step.get("source"),
            "message": message,
            "reasoning": reasoning,
            "tool_calls": calls,
            "observation": "\n".join(unmatched) or None,
            "model_name": step.get("model_name"),
            "timestamp": step.get("timestamp"),
            "metrics": step.get("metrics"),
            "is_sidechain": bool((step.get("extra") or {}).get("is_sidechain")),
        }
        call_rows = [
            Row(
                (*key, ("call", i)),
                {**carried, **{k: c[k] for k in ("name", "arguments", "result")}, "timestamp": step.get("timestamp")},
            )
            for i, c in enumerate(calls)
        ]
        out.append((Row(key, values), call_rows))
    return out


async def load_json(path: Path) -> dict:
    return await asyncio.to_thread(lambda: json.loads(path.read_text()))


async def load_jsonl(path: Path) -> list[dict]:
    """One trajectory per line (ATIF v1.x), or record-stream JSONL (`meta`/`trajectory`/`step`, ATIF v2.0)."""

    def read() -> list[dict]:
        with path.open() as f:
            records = [json.loads(line) for line in f if line.strip()]
        assembled = _assemble_atif_v2(records)
        return assembled if assembled is not None else records

    return await asyncio.to_thread(read)


class ATIFSource(Source):
    """ATIF trajectories: .json files, one-per-line v1.x .jsonl, or v2.0 record-stream .jsonl.

    Levels: trajectory > step (> call).
    """

    levels = ("trajectory", "step")

    def __init__(self, paths: Iterable[Path]):
        self.paths = sorted(paths)
        self._from_directory = False

    def tables(self) -> dict[str, Schema]:
        return {
            "trajectories": Schema(
                ("trajectory",), {"agent": str, "model": str, "n_steps": int, "final_metrics": dict}
            ),
            "steps": Schema(("trajectory", "step"), dict(STEP_COLUMNS)),
            "tool_calls": Schema(("trajectory", "step", "call"), dict(TOOL_CALL_COLUMNS)),
        }

    def trajectory_id(self, path: Path, data: dict) -> str:
        return data.get("trajectory_id") or data.get("session_id") or str(path)

    async def documents(self) -> AsyncIterator[tuple[Path, dict]]:
        for path in self.paths:
            docs = await load_jsonl(path) if path.suffix == ".jsonl" else [await load_json(path)]
            for data in docs:
                if self._from_directory and not (isinstance(data, dict) and isinstance(data.get("steps"), list)):
                    continue
                yield path, data

    async def events(self, table: str) -> AsyncIterator[Event]:
        async for path, data in self.documents():
            prefix = (("trajectory", self.trajectory_id(path, data)),)
            if table == "trajectories":
                agent = data.get("agent") or {}
                yield RowAdded(
                    Row(
                        prefix,
                        {
                            "agent": agent.get("name"),
                            "model": agent.get("model_name"),
                            "n_steps": len(data.get("steps", [])),
                            "final_metrics": data.get("final_metrics"),
                        },
                    )
                )
            else:
                for step, calls in step_rows(data, prefix, {}):
                    if table == "steps":
                        yield RowAdded(step)
                    else:
                        for call in calls:
                            yield RowAdded(call)
                        yield Closed(step.key)
            yield Closed(prefix)


def read_atif(path: str | Path | Iterable[str | Path]) -> ATIFSource:
    """A .json or .jsonl file, a directory (searched for both), a glob, or a list of paths.

    Directory discovery only includes objects with a steps array, which may be empty.
    """
    paths = find_files(path, ("*.json", "*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no ATIF files found at {path}")
    source = ATIFSource(paths)
    source._from_directory = isinstance(path, (str, Path)) and Path(path).expanduser().is_dir()
    return source
