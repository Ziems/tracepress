"""Harbor jobs: trial metadata from result.json, steps from the ATIF trajectory.

Levels: dataset > task > trial > step. Job, agent and model are columns, so a task's
trials can be compared across jobs with `group_by("task")`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..rows import Closed, Event, Key, Row, RowAdded
from ..schema import Schema
from .atif import clean_content, load_json, step_rows
from .base import STEP_COLUMNS, STEP_RECORD, TOOL_CALL_COLUMNS, Source, duration_s

TRIAL_COLUMNS = {
    "job_id": str,
    "agent": str,
    "model": str,
    "agent_kwargs": dict,
    "reward": float,
    "exception_type": str,
    "exception_message": str,
    "cost_usd": float,
    "input_tokens": int,
    "output_tokens": int,
    "cache_tokens": int,
    "started_at": str,
    "finished_at": str,
    "duration_s": float,
    "path": str,
    "instruction": str,  # the task the agent was given: the trajectory's first user message
}

# Small trial fields copied onto steps, tool calls and tests so they can be grouped on directly.
CARRIED = ("job_id", "agent", "model")

TEST_COLUMNS = {"name": str, "status": str, "duration_ms": int, "message": str, "trace": str}


@dataclass
class Trial:
    path: Path
    result: dict
    dataset: str
    task: str

    @property
    def key(self) -> Key:
        return (("dataset", self.dataset), ("task", self.task), ("trial", self.result["trial_name"]))


def _reward(result: dict) -> float | None:
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    value = rewards.get("reward")
    return float(value) if value is not None else None


def _regraded_source(trial_dir: Path) -> str | None:
    """A regraded trial's result has no source; its lock.json keeps the original trial's."""
    try:
        lock = json.loads((trial_dir / "lock.json").read_text())
    except (OSError, ValueError):
        return None
    return ((lock.get("source_trial") or {}).get("task") or {}).get("source")


def trial_values(trial: Trial) -> dict[str, Any]:
    r = trial.result
    config = r.get("config") or {}
    agent = config.get("agent") or {}
    agent_result = r.get("agent_result") or {}
    exc = r.get("exception_info") or {}
    # Regraded or imported jobs run a placeholder agent with no model_name; the model they
    # were run with is still recorded in agent_info.
    model_info = (r.get("agent_info") or {}).get("model_info") or {}
    return {
        "job_id": config.get("job_id"),
        "agent": agent.get("name"),
        "model": agent.get("model_name") or model_info.get("name"),
        "agent_kwargs": agent.get("kwargs") or {},
        "reward": _reward(r),
        "exception_type": exc.get("exception_type"),
        "exception_message": exc.get("exception_message"),
        "cost_usd": agent_result.get("cost_usd"),
        "input_tokens": agent_result.get("n_input_tokens"),
        "output_tokens": agent_result.get("n_output_tokens"),
        "cache_tokens": agent_result.get("n_cache_tokens"),
        "started_at": r.get("started_at"),
        "finished_at": r.get("finished_at"),
        "duration_s": duration_s(r.get("started_at"), r.get("finished_at")),
        "path": str(trial.path),
    }


class HarborSource(Source):
    levels = ("dataset", "task", "trial", "step")

    def __init__(self, trials: list[Trial]):
        self.trial_dirs = trials
        self._trajectories: dict[Path, dict | None] = {}
        self._inflight: dict[tuple[asyncio.AbstractEventLoop, Path], asyncio.Task[dict]] = {}

    def tables(self) -> dict[str, Schema]:
        carried = {c: str for c in CARRIED}
        per_trial = {c: 3 for c in CARRIED}  # one value per trial (dataset > task > trial)
        return {
            "trials": Schema(self.levels[:3], dict(TRIAL_COLUMNS)),
            "steps": Schema(self.levels, {**carried, **STEP_COLUMNS}, per_trial, STEP_RECORD),
            "tool_calls": Schema((*self.levels, "call"), {**carried, **TOOL_CALL_COLUMNS}, per_trial),
            "tests": Schema((*self.levels[:3], "test"), {**carried, **TEST_COLUMNS}, per_trial),
        }

    async def _trajectory(self, trial: Trial) -> dict | None:
        """Read and cache a trial's `agent/trajectory.json` once, even across concurrent tables."""
        path = trial.path / "agent" / "trajectory.json"
        if path in self._trajectories:
            return self._trajectories[path]
        if not path.exists():
            self._trajectories[path] = None
            return None
        key = (asyncio.get_running_loop(), path)
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(load_json(path))
            self._inflight[key] = task
        try:
            data = await asyncio.shield(task)
        finally:
            self._inflight.pop(key, None)
        self._trajectories[path] = data
        return data

    async def events(self, table: str) -> AsyncIterator[Event]:
        # Batch: every trial is finished, so close each task and dataset as soon as
        # its trials have been emitted. Streaming closure for Harbor is still open.
        by_task: dict[tuple[str, str], list[Trial]] = {}
        for trial in self.trial_dirs:
            by_task.setdefault((trial.dataset, trial.task), []).append(trial)
        datasets = sorted({d for d, _ in by_task})
        for dataset in datasets:
            for (d, task), trials in sorted(by_task.items()):
                if d != dataset:
                    continue
                for trial in trials:
                    async for event in self._trial_events(trial, table):
                        yield event
                    yield Closed(trial.key)
                yield Closed(trial.key[:2])
            yield Closed((("dataset", dataset),))

    async def _trial_events(self, trial: Trial, table: str) -> AsyncIterator[Event]:
        values = trial_values(trial)
        carried = {c: values[c] for c in CARRIED}
        if table == "trials":
            data = await self._trajectory(trial)
            yield RowAdded(Row(trial.key, {**values, "instruction": _instruction(data)}))
        elif table == "tests":
            ctrf = trial.path / "verifier" / "ctrf.json"
            if ctrf.exists():
                data = await load_json(ctrf)
                for test in (data.get("results") or {}).get("tests", []):
                    yield RowAdded(
                        Row(
                            (*trial.key, ("test", test.get("name"))),
                            {
                                **carried,
                                "name": test.get("name"),
                                "status": test.get("status"),
                                "duration_ms": test.get("duration"),
                                "message": test.get("message"),
                                "trace": test.get("trace"),
                            },
                        )
                    )
        else:
            data = await self._trajectory(trial)
            if data is None:
                return  # the agent crashed before writing one; the trial row still exists
            for step, calls in step_rows(data, trial.key, carried):
                if table == "steps":
                    yield RowAdded(step)
                else:
                    for call in calls:
                        yield RowAdded(call)
                    yield Closed(step.key)


def _instruction(data: dict | None) -> str | None:
    if data is None:
        return None
    for step in data.get("steps", []):
        if step.get("source") == "user":
            msg = clean_content(step.get("message"))
            if msg:
                return msg
    return None


def _is_trial_result(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and "trial_name" in data else None


def read_harbor(path: str | Path, tasks: list[str] | None = None, limit: int | None = None) -> HarborSource:
    """A Harbor job directory, its `trials/` directory, or a directory of jobs.

    `tasks` keeps only those tasks (full `org/name` or just `name`); `limit` keeps the
    first N trials in (task, trial) order, handy for cheap test runs.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(root)
    found = []
    for result_path in sorted(root.rglob("result.json")):
        if not (result_path.parent / "config.json").exists():
            continue  # not a trial directory (e.g. a result.json inside artifacts/)
        result = _is_trial_result(result_path)
        if result is None:
            continue
        task = result.get("task_name") or result["trial_name"].rsplit("__", 1)[0]
        dataset = result.get("source") or _regraded_source(result_path.parent) or "local"
        if tasks and task not in tasks and task.rsplit("/", 1)[-1] not in tasks:
            continue
        found.append(Trial(result_path.parent, result, dataset, task))
    found.sort(key=lambda t: (t.dataset, t.task, t.result["trial_name"]))
    if limit is not None:
        found = found[:limit]
    if not found:
        raise FileNotFoundError(f"no Harbor trials found under {root}")
    return HarborSource(found)
