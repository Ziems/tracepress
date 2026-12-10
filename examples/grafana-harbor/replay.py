"""Make finished Harbor runs look like an eval that's running right now.

You don't need this file to monitor your own runs: it's how the demo turns old trial folders
into a live stream. `harbor_replay(...)` reads a Harbor trials directory and plays it back
with every trial launched together (the five models' runs were made on different days),
each keeping its own step-to-step timing.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tracepress as tp
from tracepress.adapters.harbor import HarborAdapter


def harbor_replay(
    trials_dir: str | Path,
    speed: float | None = 12.0,
    sample: int | None = None,
    models: str | Path | None = None,
    stagger: float = 300.0,
) -> tp.Adapter:
    """The trials in `trials_dir`, replayed live at `speed` (12 = five minutes of agent time per minute).

    `speed=None` plays as fast as possible (e.g. to fill the LM cache). `sample` keeps the first N
    trials of each task for each model. `models` is a `models.json` naming each trial's model
    (default: next to the job); trials not in it keep the model id Harbor recorded.
    """
    trials_dir = Path(trials_dir)
    models_file = Path(models) if models else trials_dir.parent.parent / "models.json"
    names = {}
    if models_file.exists():
        names = {t["name"]: name for name, m in json.loads(models_file.read_text()).items() for t in m["trials"]}
    harbor = tp.read.harbor(trials_dir)
    if sample:
        harbor = _sample(harbor, names, sample)
    t0 = time.time()
    launched = LaunchedTogether(harbor, t0, stagger, names)
    print(f"replaying {len(harbor.trial_dirs)} trials" + (f" at {speed}x" if speed else ""))
    return tp.replay(launched, speed=speed, start=t0) if speed else tp.replay(launched)


def _ts(value: Any) -> float | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat().replace("+00:00", "Z")


class LaunchedTogether(tp.Adapter):
    """A Harbor source with every trial moved to start at once (within `stagger` seconds).

    Each trial keeps its own timing, step to step, but starts at `t0` plus a small offset (its
    launch order within its job, spread over `stagger` seconds), as if the whole eval had been
    submitted at once. `names` maps trial directory names to model names.
    """

    def __init__(self, source: tp.Adapter, t0: float, stagger: float = 300.0, names: dict[str, str] | None = None):
        self.source, self.levels = source, source.levels
        self.t0, self.stagger, self.names = t0, stagger, names or {}
        self._shifts: dict[Any, tuple[float, float, float]] | None = None  # trial key -> (shift, first, last)
        self._models: dict[Any, str] = {}  # trial key -> model name
        self._lock = asyncio.Lock()

    def tables(self):
        return self.source.tables()

    async def _plan(self) -> dict[Any, tuple[float, float, float]]:
        async with self._lock:
            if self._shifts is not None:
                return self._shifts
            spans: dict[Any, list[float]] = {}
            async for event in self.source.events("steps"):
                if isinstance(event, tp.RowAdded) and (t := _ts(event.row.values.get("timestamp"))):
                    s = spans.setdefault(event.row.key[:3], [t, t])
                    s[0], s[1] = min(s[0], t), max(s[1], t)
            jobs: dict[str, list[tuple[float, Any]]] = {}
            async for event in self.source.events("trials"):
                if isinstance(event, tp.RowAdded):
                    row = event.row
                    model = self.names.get(Path(row.values.get("path") or "").name) or row.values.get("model")
                    if model:
                        self._models[row.key] = model
                    if row.key not in spans:  # crashed before writing a trajectory: use result.json's times
                        start = _ts(row.values.get("started_at")) or 0.0
                        spans[row.key] = [start, start + min(row.values.get("duration_s") or 60.0, 600.0)]
                    jobs.setdefault(row.values.get("job_id") or "", []).append((spans[row.key][0], row.key))
            self._shifts = {}
            for members in jobs.values():
                members.sort(key=lambda m: m[0])
                for rank, (_, key) in enumerate(members):
                    first, last = spans[key]
                    launch = self.t0 + self.stagger * rank / max(len(members), 1)
                    self._shifts[key] = (launch - first, first, last)
            return self._shifts

    async def events(self, table: str):
        shifts = await self._plan()
        async for event in self.source.events(table):
            if not isinstance(event, tp.RowAdded):
                yield event
                continue
            row = event.row
            shift, first, last = shifts.get(row.key[:3], (0.0, 0.0, 0.0))
            values = {**row.values, "model": self._models.get(row.key[:3], row.values.get("model"))}
            if table == "trials":
                values.update(started_at=_iso(first + shift), finished_at=_iso(last + shift), duration_s=last - first)
            elif (t := _ts(values.get("timestamp"))) is not None:
                values["timestamp"] = _iso(t + shift)
            yield tp.RowAdded(tp.Row(row.key, values, row.final, row.version))


def _sample(harbor: HarborAdapter, names: dict[str, str], per_cell: int) -> HarborAdapter:
    """The first `per_cell` trials of each task for each model, for a cheaper run."""
    kept, counts = [], {}
    for trial in harbor.trial_dirs:
        agent = (trial.result.get("config") or {}).get("agent") or {}
        model = agent.get("model_name") or ((trial.result.get("agent_info") or {}).get("model_info") or {}).get("name")
        cell = (trial.task, names.get(trial.path.name) or model)
        counts[cell] = counts.get(cell, 0) + 1
        if counts[cell] <= per_cell:
            kept.append(trial)
    return HarborAdapter(kept)
