"""Replay a Terminal-Bench eval as if it were running right now, and watch it live in Grafana.

    docker compose up -d                       # Grafana + Loki + Tempo on :3000, OTLP on :4318
    uv run python live.py ../../example_harbor_jobs/tb41_models/trials --speed 60

Five models' Terminal-Bench 4.1 runs, launched together: every trial starts within the first
few minutes of the replay, and everything inside a trial (each step, its finish) keeps its
real timing. `--speed 60` plays an hour of agent time in a minute.

Three pipelines watch the stream, each writing to Grafana through the OTLP sink:

- trial_started: one row when a trial's first step arrives.
- trial_result: one row when a trial finishes: model, task, reward, cost.
- early_warning: an LM judge folding over each trial's steps as they happen, asking "is this
  agent stuck or about to fail?" Its running verdict goes out after every step (as Loki logs;
  `updates=True`), so a warning shows up while the trial is still going.

Grafana's "TracePress: live eval" dashboard turns those into a leaderboard and an alert feed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tracepress as tp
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


def trial_started(steps: tp.Table) -> tp.Table:
    """One row per trial, at its first step."""
    seen: set = set()

    def first(row: tp.Row) -> bool:
        if row.key[:3] in seen:
            return False
        seen.add(row.key[:3])
        return True

    return steps.filter(first).select("model")


def trial_result(trials: tp.Table) -> tp.Table:
    """One row per finished trial: did it pass, what it cost, how long it took."""
    return trials.map(
        lambda r: {
            "passed": r.reward == 1,
            "outcome": "passed" if r.reward == 1 else "failed" if r.reward is not None else "errored",
            "minutes": round((r.duration_s or 0) / 60, 1),
        },
        columns={"passed": bool, "outcome": str, "minutes": float},
    ).select("model", "reward", "passed", "outcome", "cost_usd", "minutes", "exception_type")


JUDGE = (
    "You are watching an AI coding agent work on a terminal task, live, one step at a time. "
    "The first step is the task it was given. `previous_notes` is your running note on the run so far. "
    "Update `notes` (at most 3 sentences) with the newest step. Set `stuck` when the agent is looping, "
    "repeating a failing approach, flailing without progress, or doing something that will make it fail "
    "(e.g. giving up, gaming the tests, breaking the environment). Don't flag ordinary exploration or a "
    "single error it is about to fix. `concern` says what's wrong in under 15 words, or 'none'."
)


def early_warning(steps: tp.Table, lm: str | None = None) -> tp.Table:
    """An LM judge's running verdict on each trial, updated after every step.

    `new_flag` marks the first update that flags a trial, for an alert feed; `first_flag_step` and
    `flag_concern` remember when that was and why, to check against the trial's outcome. A trial
    stays flagged once flagged, even if the judge later thinks it recovered.
    """
    flagged_at: dict = {}

    def step_text(row: tp.Row) -> dict:
        calls = [
            f"{c.get('name')}({clip(c.get('arguments'), 300)}) -> {clip(c.get('result'), 600)}"
            for c in row.tool_calls or []
        ]
        parts = [f"[{row.source}]", clip(row.message or "", 1500), *calls]
        if row.observation:
            parts.append(clip(row.observation, 600))
        return {"step_text": "\n".join(p for p in parts if p)}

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
            "first_flag_step": first_step,
            "flag_concern": first_concern,  # what the judge said when it first flagged the trial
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
            columns={"status": str, "new_flag": bool, "steps_seen": int, "first_flag_step": int, "flag_concern": str},
        )
    )


def warning_outcome(warnings: tp.Table, results: tp.Table) -> tp.Table:
    """Each trial's final verdict next to how it actually ended: did the warning come true?"""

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
        .join(results, on="trial", columns=["outcome", "minutes"])
        .map(verdict, columns={"flagged": bool, "verdict": str})
        .select("model", "outcome", "flagged", "verdict", "first_flag_step", "steps_seen", "minutes", "flag_concern")
    )


# --- Run ----------------------------------------------------------------------------------------


async def main(args: argparse.Namespace) -> None:
    trials_dir = Path(args.trials)
    models_file = Path(args.models) if args.models else trials_dir.parent.parent / "models.json"
    names = {}
    if models_file.exists():
        names = {t["name"]: name for name, m in json.loads(models_file.read_text()).items() for t in m["trials"]}
    harbor = tp.read.harbor(trials_dir, tasks=args.tasks, limit=args.limit)
    t0 = time.time()
    src = tp.replay(LaunchedTogether(harbor, t0, args.stagger, names), speed=args.speed, start=t0)
    steps, trials = src.steps, src.trials  # one read of each, shared by every output
    print(f"replaying {len(harbor.trial_dirs)} trials at {args.speed}x into {args.otlp}")

    def sink(name: str, **kw) -> tp.Sink:
        return tp.sinks.otlp(args.otlp, name=name, **kw)

    results = trial_result(trials)
    outputs: dict[tp.Table, tp.Sink] = {
        trial_started(steps): sink("trial_started"),
        results: sink("trial_result", score="reward", label="outcome"),
    }
    if not args.no_judge:
        warnings = early_warning(steps, lm=args.lm)
        outputs[warnings] = sink("early_warning", label="status", explanation="concern", updates=True)
        outputs[warning_outcome(warnings, results)] = sink(
            "warning_outcome", label="verdict", explanation="flag_concern"
        )
    for stats in await tp.ato(outputs):
        print(stats)
    print(tp.last_run())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory, e.g. example_harbor_jobs/tb41_models/trials")
    parser.add_argument("--models", help="models.json, naming each trial's model (default: next to the job)")
    parser.add_argument("--speed", type=float, default=60.0, help="replay speed; 60 = an hour per minute")
    parser.add_argument("--stagger", type=float, default=300.0, help="seconds over which each model's trials launch")
    parser.add_argument("--tasks", nargs="*", help="only these tasks")
    parser.add_argument("--limit", type=int, help="only the first N trials (for a cheap try)")
    parser.add_argument("--otlp", default=OTLP, help="OTLP/HTTP endpoint")
    parser.add_argument("--lm", default="openrouter:openai/gpt-6-luna", help="the judge's model")
    parser.add_argument("--no-judge", action="store_true", help="skip the LM judge (no API key needed)")
    asyncio.run(main(parser.parse_args()))
