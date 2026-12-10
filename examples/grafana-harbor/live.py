"""Replay a Terminal-Bench eval as if it were running right now, and watch it live in Grafana.

    docker compose up -d                       # Grafana + Loki + Tempo on :3000, OTLP on :4318
    uv run python live.py ../../example_harbor_jobs/tb41_models/trials

Five models' Terminal-Bench 4.1 runs, launched together: every trial starts within the first
few minutes of the replay, and everything inside a trial (each step, its finish) keeps its
real timing. `--speed 12` (the default) plays five minutes of agent time in a minute.

One TracePress run watches the stream and writes each of these to Grafana through the OTLP sink:

- trial_started: a trial's first step. task_summary: a one-line summary of each task, from the
  instructions its first trial was given.
- trial_result: each trial when it finishes: model, task, reward, cost.
- early_warning: an LM judge folding over each trial's steps as they happen ("is this agent stuck
  or heading for failure?"). Its running verdict goes out after every step (as Loki logs;
  `updates=True`), so a warning shows up while the trial is still going.
- warning_outcome: each trial's warning (or none) next to how it ended.
- failure: why each failed trial failed, from the judge's notes, its last steps and its error.
- task_story: per task, a running summary of how runs are failing on it.

Grafana's "TracePress: live eval" dashboard turns those into a race, a task board, failure
modes, what's running now, and the early warnings.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import pickle
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import dspy

import tracepress as tp
from tracepress.adapters.harbor import HarborAdapter
from tracepress.pipelines.harbor import clip

OTLP = "http://localhost:4318"


# --- The replay: every trial launched together ---------------------------------------------


def _ts(value: Any) -> float | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat().replace("+00:00", "Z")


class LaunchedTogether(tp.Adapter):
    """A Harbor source with every trial moved to start at once (within `stagger` seconds).

    The five models were run on different days, some with trials spread over a day or two;
    replayed as recorded, they'd play one after another. Here each trial keeps its own timing,
    step to step, but starts at `t0` plus a small offset (its launch order within its job, spread
    over `stagger` seconds), as if the whole eval had been submitted at once.

    `names` maps trial directory names to model names (from `models.json`); a trial not in it
    keeps its model id.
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
            trials: dict[Any, dict] = {}
            async for event in self.source.events("trials"):
                if isinstance(event, tp.RowAdded):
                    row = event.row
                    trials[row.key] = row.values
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

    def _model(self, key, values: dict) -> str | None:
        return self._models.get(key[:3], values.get("model"))

    async def events(self, table: str):
        shifts = await self._plan()
        async for event in self.source.events(table):
            if not isinstance(event, tp.RowAdded):
                yield event
                continue
            row = event.row
            shift, first, last = shifts.get(row.key[:3], (0.0, 0.0, 0.0))
            values = {**row.values, "model": self._model(row.key, row.values)}
            if table == "trials":
                values.update(started_at=_iso(first + shift), finished_at=_iso(last + shift), duration_s=last - first)
            elif (t := _ts(values.get("timestamp"))) is not None:
                values["timestamp"] = _iso(t + shift)
            yield tp.RowAdded(tp.Row(row.key, values, row.final, row.version))


# --- Pipelines --------------------------------------------------------------------------------


def first_per(level: str):
    """A filter that keeps the first row seen for each value of a key level (each trial, each task)."""
    seen: set = set()

    def keep(row: tp.Row) -> bool:
        value = row.get(level)
        if value in seen:
            return False
        seen.add(value)
        return True

    return keep


def task_summary(first_steps: tp.Table, lm: str | None = None) -> tp.Table:
    """One line on what each task asks, from the instructions its first trial got (step 1)."""
    return (
        first_steps.filter(first_per("task"))
        .map(lambda r: {"prompt": clip(r.message or "", 6000)}, columns={"prompt": str})
        .lm_map(
            "task, prompt -> summary",
            instructions="Say what this terminal task asks the agent to do, in one plain sentence of at most 20 "
            "words, with the concrete deliverable (no preamble, no 'The task').",
            lm=lm,
        )
        .select("summary")
    )


def trial_result(trials: tp.Table) -> tp.Table:
    """One row per finished trial: did it pass, what it cost, how long it took."""
    return trials.map(
        lambda r: {
            "passed": r.reward == 1,
            "outcome": "passed" if r.reward == 1 else "failed" if r.reward is not None else "errored",
            "minutes": round((r.duration_s or 0) / 60, 1),
        },
        columns={"passed": bool, "outcome": str, "minutes": float},
    ).select("model", "reward", "passed", "outcome", "cost_usd", "minutes", "exception_type", "exception_message")


def on_frontier(points: dict, cost: str, skip_zero: bool = False) -> set:
    """Models no other model beats on both pass rate (higher) and `cost` (lower)."""
    pts = {m: p for m, p in points.items() if not (skip_zero and not p[cost])}
    return {
        m
        for m, p in pts.items()
        if not any(
            q["pass_rate"] >= p["pass_rate"]
            and q[cost] <= p[cost]
            and (q["pass_rate"], q[cost]) != (p["pass_rate"], p[cost])
            for n, q in pts.items()
            if n != m
        )
    }


def frontier(results: tp.Table) -> tp.Table:
    """Each model's pass rate, time and cost per trial so far, and which models are on the two Pareto
    frontiers (pass rate vs time, pass rate vs cost). Every finished trial re-emits all the models'
    points, since one result can move a model on or off a frontier."""
    totals: dict = {}

    def points(row: tp.Row) -> dict:
        t = totals.setdefault(row.model, {"n": 0, "passed": 0, "minutes": 0.0, "cost": 0.0})
        t["n"] += 1
        t["passed"] += bool(row.passed)
        t["minutes"] += row.minutes or 0.0
        t["cost"] += row.cost_usd or 0.0
        pts = {
            m: {
                "pass_rate": round(v["passed"] / v["n"], 4),
                "minutes_per_trial": round(v["minutes"] / v["n"], 2),
                "cost_per_trial": round(v["cost"] / v["n"], 3),
            }
            for m, v in totals.items()
        }
        fast = on_frontier(pts, "minutes_per_trial")
        cheap = on_frontier(pts, "cost_per_trial", skip_zero=True)  # some harnesses report no cost
        return {
            "points": [
                {"model": m, **p, "time_frontier": m in fast, "cost_frontier": m in cheap}
                for m, p in sorted(pts.items())
            ]
        }

    columns = {
        "pass_rate": float,
        "minutes_per_trial": float,
        "cost_per_trial": float,
        "time_frontier": bool,
        "cost_frontier": bool,
    }
    return (
        results.map(points, columns={"points": list})
        .explode("points", level="point")
        .map(
            lambda r: {c: r.get(c) for c in ("model", *columns)},
            columns={"model": str, **columns},
        )
        .select("model", *columns)
    )


JUDGE = (
    "You are watching an AI coding agent work on a terminal task, live, one step at a time. "
    "The first step is the task it was given. `previous_notes` is your running note on the run so far. "
    "Update `notes` (at most 3 sentences) with the newest step. Set `stuck` when the agent is looping, "
    "repeating a failing approach, flailing without progress, or doing something that will make it fail "
    "(e.g. giving up, gaming the tests, breaking the environment). Don't flag ordinary exploration or a "
    "single error it is about to fix. `concern` says what's wrong in under 15 words, or 'none'."
)


class _Trace:
    """What the judge's outputs need from a trial's steps beyond its own state: timing, last steps."""

    def __init__(self) -> None:
        self.first: dict = {}
        self.last: dict = {}
        self.recent: dict = {}

    def saw(self, trial, timestamp: str | None, text: str) -> None:
        if (t := _ts(timestamp)) is not None:
            self.first.setdefault(trial, t)
            self.last[trial] = t
        self.recent.setdefault(trial, deque(maxlen=3)).append(clip(text, 800))

    def elapsed_minutes(self, trial) -> float | None:
        if trial not in self.first:
            return None
        return round((self.last[trial] - self.first[trial]) / 60, 1)


def early_warning(steps: tp.Table, lm: str | None = None) -> tp.Table:
    """An LM judge's running verdict on each trial, updated after every step.

    `new_flag` marks the first update that flags a trial, for an alert feed; `first_flag_step` and
    `flag_concern` remember when that was and why, to check against the trial's outcome. A trial
    stays flagged once flagged, even if the judge later thinks it recovered. The final row also
    carries the trial's last few steps (`recent`), for diagnosing a failure.
    """
    flagged_at: dict = {}
    trace = _Trace()

    def step_text(row: tp.Row) -> dict:
        calls = [
            f"{c.get('name')}({clip(c.get('arguments'), 300)}) -> {clip(c.get('result'), 600)}"
            for c in row.tool_calls or []
        ]
        parts = [f"[{row.source}]", clip(row.message or "", 1500), *calls]
        if row.observation:
            parts.append(clip(row.observation, 600))
        text = "\n".join(p for p in parts if p)
        trace.saw(row.key[:3], row.timestamp, text)
        return {"step_text": text}

    def status(row: tp.Row) -> dict:
        trial = row.key[:3]
        steps_seen = row.version if not row.final else max(row.version - 1, 0)
        new = bool(row.stuck) and trial not in flagged_at
        if new:
            flagged_at[trial] = (steps_seen, row.concern)
        first_step, first_concern = flagged_at.get(trial, (None, None))
        return {
            "status": "flagged" if row.stuck else "ok",
            "new_flag": new,
            "steps_seen": steps_seen,
            "elapsed_min": trace.elapsed_minutes(trial),
            "first_flag_step": first_step,
            "flag_concern": first_concern,  # what the judge said when it first flagged the trial
            "recent": "\n---\n".join(trace.recent.get(trial, ())) if row.final else None,
            "done": int(row.final),  # a number, so a dashboard can tell "ever finished" with a max
        }

    return (
        steps.map(step_text, columns={"step_text": str})
        .group_by("trial")
        .lm_fold(
            "notes, model, step_text -> notes, stuck: bool, concern",
            instructions=JUDGE,
            emit="update",
            lm=lm,
        )
        .map(
            status,
            columns={
                "status": str,
                "new_flag": bool,
                "steps_seen": int,
                "elapsed_min": float,
                "first_flag_step": int,
                "flag_concern": str,
                "recent": str,
                "done": int,
            },
        )
    )


def warning_outcome(warnings: tp.Table, results: tp.Table) -> tp.Table:
    """Each trial's final verdict next to how it ended: did the warning come true?"""

    def verdict(row: tp.Row) -> dict:
        flagged, failed = row.first_flag_step is not None, row.outcome != "passed"
        return {
            "flagged": flagged,
            "verdict": {
                (True, True): "caught",
                (True, False): "false alarm",
                (False, True): "missed",
                (False, False): "clean pass",
            }[(flagged, failed)],
        }

    return (
        warnings.filter(lambda r: r.final)  # the verdict once the trial's last step is in
        .join(results, on="trial", columns=["outcome", "minutes", "cost_usd", "exception_type", "exception_message"])
        .map(verdict, columns={"flagged": bool, "verdict": str})
    )


FAILURE_MODES = (
    "wrong answer, claimed success",
    "gave up",
    "ran out of time",
    "stuck in a loop",
    "broke the environment",
    "misread the task",
    "tooling or harness error",
    "other",
)


DIAGNOSE = dspy.Signature(
    "task, notes, recent, exception_type -> failure_mode, why",
    "An AI coding agent failed a terminal task. From a live monitor's `notes` on the run, its `recent` "
    "steps and any harness error (`exception_type`), say how it failed. `why` is one concrete sentence (at "
    "most 25 words) about this run, naming what it did wrong, not a generic category.",
).with_updated_fields("failure_mode", type_=Literal[FAILURE_MODES])


def failures(outcomes: tp.Table, lm: str | None = None) -> tp.Table:
    """Why each failed trial failed."""
    return (
        outcomes.filter(lambda r: r.outcome != "passed")
        .lm_map(DIAGNOSE, lm=lm)
        .select("model", "outcome", "failure_mode", "why", "minutes", "cost_usd")
    )


def task_story(failed: tp.Table, lm: str | None = None) -> tp.Table:
    """Per task, a running summary of how runs fail on it, rewritten as each failure lands."""
    return failed.group_by("task").lm_reduce(
        "task, model, failure_mode, why -> story",
        instructions="These are diagnoses of failed runs on one terminal task, by several models. In at most 2 "
        "sentences, say how runs are failing on this task and how the models differ. Be concrete.",
        emit="update",
        lm=lm,
    )


# --- Run ----------------------------------------------------------------------------------------


def sample(harbor: HarborAdapter, names: dict[str, str], per_cell: int) -> HarborAdapter:
    """The first `per_cell` trials of each task for each model, for a cheaper run."""
    kept, counts = [], {}
    for trial in harbor.trial_dirs:
        cell = (trial.task, names.get(trial.path.name) or trial_model(trial))
        counts[cell] = counts.get(cell, 0) + 1
        if counts[cell] <= per_cell:
            kept.append(trial)
    return HarborAdapter(kept)


def trial_model(trial) -> str | None:
    agent = (trial.result.get("config") or {}).get("agent") or {}
    return agent.get("model_name") or ((trial.result.get("agent_info") or {}).get("model_info") or {}).get("name")


def build(src: tp.Adapter, lm: str | None, judge: bool = True) -> dict[str, tp.Table]:
    """Every output, by name. Built on one read of each table, so they share their work."""
    steps, trials = src.steps, src.trials
    first_steps = steps.filter(first_per("trial"))
    results = trial_result(trials)
    out = {"trial_started": first_steps.select("model"), "trial_result": results, "frontier": frontier(results)}
    if judge:
        warnings = early_warning(steps, lm=lm)
        outcomes = warning_outcome(warnings, results)
        failed = failures(outcomes, lm=lm)
        out |= {
            "task_summary": task_summary(first_steps, lm=lm),
            "early_warning": warnings.select(
                "model",
                "status",
                "concern",
                "notes",
                "new_flag",
                "steps_seen",
                "elapsed_min",
                "first_flag_step",
                "done",
            ),
            "warning_outcome": outcomes.select(
                "model",
                "outcome",
                "verdict",
                "flagged",
                "first_flag_step",
                "steps_seen",
                "minutes",
                "flag_concern",
            ),
            "failure": failed,
            "task_story": task_story(failed, lm=lm),
        }
    return out


SINK_OPTIONS = {
    "trial_result": {"score": "reward", "label": "outcome"},
    "task_summary": {"explanation": "summary"},
    "early_warning": {"label": "status", "explanation": "concern", "updates": True},
    "warning_outcome": {"label": "verdict", "explanation": "flag_concern"},
    "failure": {"label": "failure_mode", "explanation": "why"},
    "task_story": {"explanation": "story", "updates": True},
}


class Recording(tp.Sink):
    """Passes rows on to `sink` and notes each write's moment, for play.py to send again later."""

    def __init__(self, sink: tp.Sink, name: str, events: list, t0: float):
        self.sink, self.name, self.events, self.t0 = sink, name, events, t0
        self.finals_only = sink.finals_only

    async def open(self, schema, pipeline):
        self.events.append((0.0, self.name, "open", schema))
        await self.sink.open(schema, pipeline)

    async def write(self, rows):
        self.events.append((time.monotonic() - self.t0, self.name, "write", rows))
        await self.sink.write(rows)

    async def closed(self, prefix):
        self.events.append((time.monotonic() - self.t0, self.name, "closed", prefix))
        await self.sink.closed(prefix)

    async def close(self):
        await self.sink.close()


async def main(args: argparse.Namespace) -> None:
    trials_dir = Path(args.trials)
    models_file = Path(args.models) if args.models else trials_dir.parent.parent / "models.json"
    names = {}
    if models_file.exists():
        names = {t["name"]: name for name, m in json.loads(models_file.read_text()).items() for t in m["trials"]}
    harbor = tp.read.harbor(trials_dir, tasks=args.tasks, limit=args.limit)
    if args.per_cell:
        harbor = sample(harbor, names, args.per_cell)
    t0 = time.time()
    launched = LaunchedTogether(harbor, t0, args.stagger, names)
    if args.warm:  # every LM call the replay will make, as fast as the model allows, into the cache
        print(f"warming the LM cache over {len(harbor.trial_dirs)} trials")
        await tp.acollect(*build(tp.replay(launched), args.lm).values())
        print(tp.last_run())
        return
    src = tp.replay(launched, speed=args.speed, start=t0)
    print(f"replaying {len(harbor.trial_dirs)} trials at {args.speed}x into {args.otlp}")
    outputs = build(src, args.lm, judge=not args.no_judge)
    sinks = {
        table: tp.sinks.otlp(args.otlp, name=name, **SINK_OPTIONS.get(name, {})) for name, table in outputs.items()
    }
    events: list = []
    if args.record:
        start = time.monotonic()
        sinks = {
            table: Recording(sink, name, events, start) for (name, table), sink in zip(outputs.items(), sinks.values())
        }
    for name, stats in zip(outputs, await tp.ato(sinks)):
        print(name, stats)
    print(tp.last_run())
    if args.record:
        options = {name: SINK_OPTIONS.get(name, {}) for name in outputs}
        with gzip.open(args.record, "wb") as f:
            pickle.dump({"options": options, "events": events}, f)
        print(f"recorded {len(events)} writes to {args.record}: play them with play.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory, e.g. example_harbor_jobs/tb41_models/trials")
    parser.add_argument("--models", help="models.json, naming each trial's model (default: next to the job)")
    parser.add_argument("--speed", type=float, default=12.0, help="replay speed; 12 = five minutes per minute")
    parser.add_argument("--stagger", type=float, default=300.0, help="seconds over which each model's trials launch")
    parser.add_argument("--tasks", nargs="*", help="only these tasks")
    parser.add_argument("--limit", type=int, help="only the first N trials (for a cheap try)")
    parser.add_argument("--per-cell", type=int, help="only the first N trials of each task for each model")
    parser.add_argument("--otlp", default=OTLP, help="OTLP/HTTP endpoint")
    parser.add_argument("--lm", default="openrouter:openai/gpt-6-luna", help="the judge's model")
    parser.add_argument("--no-judge", action="store_true", help="skip the LM judge (no API key needed)")
    parser.add_argument("--warm", action="store_true", help="make every LM call into the cache, send nothing")
    parser.add_argument("--record", help="also save what's sent, with its timing, to this file (for play.py)")
    asyncio.run(main(parser.parse_args()))
