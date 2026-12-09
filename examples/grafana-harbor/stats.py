"""How good were the early warnings? Precision, recall and lead time, from the same pipeline.

    uv run python stats.py ../../example_harbor_jobs/tb41_models/trials

Runs `live.py`'s judge over the trials as a stream (as fast as it can, so the judge's running
verdicts are produced exactly as they would be live), then checks each trial's first flag
against how the trial ended. With the LM cache warm from a live run, this costs nothing and
gives the same verdicts the dashboard showed.

- caught: flagged, then failed. false alarm: flagged, then passed. missed: failed unflagged.
- lead time: from the step the judge flagged to the trial's last step, in agent minutes.
- saved: agent time left in the caught trials when they were flagged, the time you'd get back by
  stopping them then; lost: the same for false alarms, passing runs you'd have stopped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from live import LaunchedTogether, _ts, early_warning, trial_result, warning_outcome

import tracepress as tp


def main(args: argparse.Namespace) -> None:
    trials_dir = Path(args.trials)
    models_file = trials_dir.parent.parent / "models.json"
    names = {}
    if models_file.exists():
        names = {t["name"]: n for n, m in json.loads(models_file.read_text()).items() for t in m["trials"]}
    harbor = tp.read.harbor(trials_dir, tasks=args.tasks, limit=args.limit)
    # The same inputs as live.py (so its cached verdicts are reused), streamed as fast as possible
    # so the judge emits its running verdicts.
    launched = LaunchedTogether(harbor, time.time(), names=names)
    src = tp.replay(launched)
    outcomes, step_rows = tp.collect(
        warning_outcome(early_warning(src.steps, lm=args.lm), trial_result(src.trials)),
        launched.steps.select("timestamp"),
    )
    times: dict = defaultdict(list)
    for row in step_rows:  # in key order: a trial's steps in order
        times[row.key[:3]].append(_ts(row.timestamp))

    by_model: dict[str, list] = defaultdict(list)
    for row in outcomes:
        stamps = [t for t in times.get(row.key[:3], []) if t]
        lead = None
        if row.first_flag_step and stamps:
            flagged_at = stamps[min(row.first_flag_step, len(stamps)) - 1]
            lead = (stamps[-1] - flagged_at) / 60
        by_model[row.model].append((row.verdict, lead, (stamps[-1] - stamps[0]) / 60 if stamps else 0.0))

    def line(name: str, rows: list) -> str:
        n = defaultdict(int)
        for verdict, _, _ in rows:
            n[verdict] += 1
        flagged, failed = n["caught"] + n["false alarm"], n["caught"] + n["missed"]
        leads = [lead for verdict, lead, _ in rows if verdict == "caught" and lead is not None]
        saved = sum(leads) / 60
        lost = sum(lead for verdict, lead, _ in rows if verdict == "false alarm" and lead) / 60
        hours = sum(minutes for *_, minutes in rows) / 60
        pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
        median = f"{statistics.median(leads):.0f} min" if leads else "–"
        return (
            f"| {name} | {len(rows)} | {n['caught']} | {n['false alarm']} | {n['missed']} | {n['clean pass']} | "
            f"{pct(n['caught'], flagged)} | {pct(n['caught'], failed)} | {median} | {saved:.1f} h | {lost:.1f} h | "
            f"{hours:.1f} h |"
        )

    print(
        "| Model | Trials | Caught | False alarms | Missed | Clean passes | Precision | Recall | "
        "Median lead | Saved | Lost | Agent time |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in sorted(by_model):
        print(line(name, by_model[name]))
    print(line("**All**", [r for rows in by_model.values() for r in rows]))
    print(tp.last_run())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory")
    parser.add_argument("--tasks", nargs="*", help="only these tasks")
    parser.add_argument("--limit", type=int, help="only the first N trials")
    parser.add_argument("--lm", default="openrouter:openai/gpt-6-luna", help="the judge's model (as in live.py)")
    main(parser.parse_args())
