"""Monitor coding-agent runs live in Grafana: results as they land, an LM judge watching each run
step by step, and a diagnosis of every failure.

    docker compose up -d                                    # Grafana on :3000, OTLP on :4318
    uv run python monitor.py ../../example_harbor_jobs/tb41_models/trials

Then open http://localhost:3000/d/tracepress-live-eval. The demo replays five models' finished
Terminal-Bench runs as if they were running now (see replay.py); `source()` below shows how to
watch live agents instead. Everything else works the same either way.

TracePress: https://github.com/Ziems/tracepress    Docs: https://docs.tracepress.ai
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import datetime
from typing import ClassVar, Literal

import dspy
import extras
from replay import harbor_replay

import tracepress as tp
from tracepress.pipelines.harbor import clip

LM = "openrouter:openai/gpt-6-luna"  # the judge; any model TracePress supports
RUN = "trial"  # the key level that names one run (a Harbor trial; "trace" for OpenTelemetry)


# --- 1. Where the runs come from ------------------------------------------------------------


def source(args: argparse.Namespace) -> tp.Adapter:
    """The runs to watch, as a stream of steps and finished runs.

    The demo replays finished Harbor trials at `--speed`. To watch agents live instead, have them
    send OpenTelemetry traces and receive them:

        return tp.watch.otlp(port=4319)    # 4318 is Grafana's

    Their steps have the same columns (source, message, tool_calls, observation), so the judge
    reads them as is. Three changes: set RUN = "trace" (runs are keyed by trace there); their
    steps name the model `model_name`, so map it to `model`; and traces carry no reward, so count
    `status == "ok"` as a pass in `results()` (or join your own scores).
    """
    return harbor_replay(args.trials, speed=args.speed, sample=args.sample)


# --- 2. What to watch -------------------------------------------------------------------------


def results(runs: tp.Table) -> tp.Table:
    """One row per finished run: did it pass, what it cost, how long it took."""
    return runs.map(
        lambda r: {
            "passed": r.reward == 1,
            "outcome": "passed" if r.reward == 1 else "failed" if r.reward is not None else "errored",
            "minutes": round((r.duration_s or 0) / 60, 1),
        },
        columns={"passed": bool, "outcome": str, "minutes": float},
    ).select("model", "reward", "passed", "outcome", "cost_usd", "minutes", "exception_type", "exception_message")


# The judge's instructions. Edit them, or tune them against runs you've labeled (e.g. which runs
# failed) with `.optimize(labels, metric=...)`: https://docs.tracepress.ai/cookbooks/optimize
JUDGE = (
    "You are watching an AI coding agent work on a terminal task, live, one step at a time. "
    "The first step is the task it was given. `previous_notes` is your running note on the run so far. "
    "Update `notes` (at most 3 sentences) with the newest step. Set `stuck` when the agent is looping, "
    "repeating a failing approach, flailing without progress, or doing something that will make it fail "
    "(e.g. giving up, gaming the tests, breaking the environment). Don't flag ordinary exploration or a "
    "single error it is about to fix. `concern` says what's wrong in under 15 words, or 'none'."
)


def judge(steps: tp.Table, lm: str = LM) -> tp.Table:
    """An LM judge's running verdict on each run, updated after every step.

    `lm_fold` carries the judge's `notes` from one step to the next, and `emit="update"` sends
    each new verdict out at once, so a warning shows up while the run is still going.
    """
    track = Tracker()
    return (
        steps.map(track.step, columns={"step_text": str})
        .group_by(RUN)
        .lm_fold("notes, model, step_text -> notes, stuck: bool, concern", instructions=JUDGE, emit="update", lm=lm)
        .map(track.verdict, columns=Tracker.COLUMNS)
    )


def step_text(row: tp.Row) -> str:
    """One step as the judge reads it: who acted, what they said, the tools called and what came back."""
    calls = [
        f"{c.get('name')}({clip(c.get('arguments'), 300)}) -> {clip(c.get('result'), 600)}"
        for c in row.tool_calls or []
    ]
    parts = [f"[{row.source}]", clip(row.message or "", 1500), *calls]
    if row.observation:
        parts.append(clip(row.observation, 600))
    return "\n".join(p for p in parts if p)


class Tracker:
    """Bookkeeping around the judge for the dashboard: each run's status, how far along it is,
    when it was first flagged, and its last few steps (for diagnosing a failure)."""

    COLUMNS: ClassVar[dict] = {
        "status": str,  # "flagged" or "ok"
        "new_flag": bool,  # true on the update that first flags a run: one alert per run
        "steps_seen": int,
        "elapsed_min": float,
        "first_flag_step": int,  # when and why the run was first flagged (it stays flagged)
        "flag_concern": str,
        "recent": str,  # the last few steps, on the final verdict only
        "done": int,  # 1 on the final verdict (a number, so the dashboard can take a max)
    }

    def __init__(self) -> None:
        self.recent: dict = {}  # run -> its last 3 steps
        self.span: dict = {}  # run -> (first, last) step time
        self.flagged: dict = {}  # run -> (step, concern) when first flagged

    def step(self, row: tp.Row) -> dict:
        run, text = row.key[:-1], step_text(row)
        self.recent.setdefault(run, deque(maxlen=3)).append(clip(text, 800))
        if row.timestamp:
            t = datetime.fromisoformat(row.timestamp.replace("Z", "+00:00")).timestamp()
            self.span[run] = (self.span.get(run, (t, t))[0], t)
        return {"step_text": text}

    def verdict(self, row: tp.Row) -> dict:
        run = row.key
        steps_seen = row.version if not row.final else max(row.version - 1, 0)
        new = bool(row.stuck) and run not in self.flagged
        if new:
            self.flagged[run] = (steps_seen, row.concern)
        first_step, first_concern = self.flagged.get(run, (None, None))
        first, last = self.span.get(run, (None, None))
        return {
            "status": "flagged" if row.stuck else "ok",
            "new_flag": new,
            "steps_seen": steps_seen,
            "elapsed_min": round((last - first) / 60, 1) if first is not None else None,
            "first_flag_step": first_step,
            "flag_concern": first_concern,
            "recent": "\n---\n".join(self.recent.get(run, ())) if row.final else None,
            "done": int(row.final),
        }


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


def diagnose(finished: tp.Table, lm: str = LM) -> tp.Table:
    """Why each failed run failed, from the judge's notes, its last steps and any harness error."""
    return (
        finished.filter(lambda r: r.outcome != "passed")
        .lm_map(DIAGNOSE, lm=lm)
        .select("model", "outcome", "failure_mode", "why", "minutes", "cost_usd")
    )


def first_per(level: str):
    """A filter that keeps the first row seen for each value of a key level (each run, each task)."""
    seen: set = set()

    def keep(row: tp.Row) -> bool:
        if (value := row.get(level)) in seen:
            return False
        seen.add(value)
        return True

    return keep


def build(src: tp.Adapter, lm: str = LM, with_judge: bool = True, with_extras: bool = True) -> dict[str, tp.Table]:
    """Every output, by name: each becomes a stream of records in Grafana."""
    first_steps = src.steps.filter(first_per(RUN))
    finished_runs = results(src.trials)
    out = {"trial_started": first_steps.select("model"), "trial_result": finished_runs}
    if with_judge:
        verdicts = judge(src.steps, lm)
        finished = verdicts.filter(lambda r: r.final).join(
            finished_runs, on=RUN, columns=["outcome", "minutes", "cost_usd", "exception_type", "exception_message"]
        )
        failed = diagnose(finished, lm)
        out |= {
            "early_warning": verdicts.select(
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
            "failure": failed,
        }
    if with_extras:  # the case study's extra views: Pareto frontiers, task summaries, scoring the judge
        out |= extras.build(
            first_steps, finished_runs, finished if with_judge else None, failed if with_judge else None, lm
        )
    return out


# --- 3. Send it to Grafana ----------------------------------------------------------------------

# How each output's columns map onto OpenTelemetry's GenAI evaluation fields, which Grafana can
# search and chart. `updates=True` also sends rows still being computed (the judge's running verdict).
SINK_OPTIONS = {
    "trial_result": {"score": "reward", "label": "outcome"},
    "early_warning": {"label": "status", "explanation": "concern", "updates": True},
    "failure": {"label": "failure_mode", "explanation": "why"},
    "task_summary": {"explanation": "summary"},
    "warning_outcome": {"label": "verdict", "explanation": "flag_concern"},
    "task_story": {"explanation": "story", "updates": True},
}


def sinks(outputs: dict[str, tp.Table], endpoint: str) -> dict:
    return {table: tp.sinks.otlp(endpoint, name=name, **SINK_OPTIONS.get(name, {})) for name, table in outputs.items()}


async def main(args: argparse.Namespace) -> None:
    outputs = build(source(args), args.lm, with_judge=not args.no_judge, with_extras=not args.no_extras)
    for name, stats in zip(outputs, await tp.ato(sinks(outputs, args.otlp))):  # one run feeds every output
        print(name, stats)
    print(tp.last_run())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory, e.g. example_harbor_jobs/tb41_models/trials")
    parser.add_argument("--speed", type=float, default=12.0, help="replay speed; 12 = five minutes per minute")
    parser.add_argument("--sample", type=int, help="only the first N trials of each task for each model")
    parser.add_argument("--otlp", default="http://localhost:4318", help="where Grafana receives OTLP")
    parser.add_argument("--lm", default=LM, help="the judge's model")
    parser.add_argument("--no-judge", action="store_true", help="results only (no API key needed)")
    parser.add_argument("--no-extras", action="store_true", help="skip the case study's extra views")
    asyncio.run(main(parser.parse_args()))
