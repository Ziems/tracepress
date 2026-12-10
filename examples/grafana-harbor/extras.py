"""The case study's extra views, on top of monitor.py's results, judge and diagnoses.

- frontier: each model's pass rate, time and cost per run so far, and which models are on the
  Pareto frontiers (pass rate vs time, pass rate vs cost).
- task_summary: one line on what each task asks.
- warning_outcome: each run's warning (or none) next to how it ended: did the judge call it?
- task_story: per task, a running summary of how runs fail on it.

`monitor.py --no-extras` leaves these out; the dashboard's Leaderboard, Running now and Failure
modes sections don't need them.
"""

from __future__ import annotations

import tracepress as tp
from tracepress.pipelines.harbor import clip


def build(
    first_steps: tp.Table,
    results: tp.Table,
    finished: tp.Table | None,
    failed: tp.Table | None,
    lm: str,
) -> dict[str, tp.Table]:
    out = {"frontier": frontier(results)}
    if finished is not None and failed is not None:  # these need the judge
        out |= {
            "task_summary": task_summary(first_steps, lm),
            "warning_outcome": warning_outcome(finished),
            "task_story": task_story(failed, lm),
        }
    return out


def frontier(results: tp.Table) -> tp.Table:
    """Every finished run re-emits all the models' points, since one result can move a model on or
    off a frontier. Each point is a row: `explode` turns the list into one row per model."""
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
        .map(lambda r: {c: r.get(c) for c in ("model", *columns)}, columns={"model": str, **columns})
        .select("model", *columns)
    )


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


def task_summary(first_steps: tp.Table, lm: str) -> tp.Table:
    """One line on what each task asks, from the instructions its first run got (its first step)."""
    seen: set = set()

    def first_of_task(row: tp.Row) -> bool:
        new = row.get("task") not in seen
        seen.add(row.get("task"))
        return new

    return (
        first_steps.filter(first_of_task)
        .map(lambda r: {"prompt": clip(r.message or "", 6000)}, columns={"prompt": str})
        .lm_map(
            "task, prompt -> summary",
            instructions="Say what this terminal task asks the agent to do, in one plain sentence of at most 20 "
            "words, with the concrete deliverable (no preamble, no 'The task').",
            lm=lm,
        )
        .select("summary")
    )


def warning_outcome(finished: tp.Table) -> tp.Table:
    """Each run's final verdict next to how it ended: caught, false alarm, missed or clean pass."""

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

    return finished.map(verdict, columns={"flagged": bool, "verdict": str}).select(
        "model", "outcome", "verdict", "flagged", "first_flag_step", "steps_seen", "minutes", "flag_concern"
    )


def task_story(failed: tp.Table, lm: str) -> tp.Table:
    """Per task, a running summary of how runs fail on it, rewritten as each failure lands."""
    return failed.group_by("task").lm_reduce(
        "task, model, failure_mode, why -> story",
        instructions="These are diagnoses of failed runs on one terminal task, by several models. In at most 2 "
        "sentences, say how runs are failing on this task and how the models differ. Be concrete.",
        emit="update",
        lm=lm,
    )
