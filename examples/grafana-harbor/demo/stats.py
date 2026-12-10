"""How good were the early warnings? Precision, recall and lead time, from the same pipeline.

    uv run python demo/stats.py ../../example_harbor_jobs/tb41_models/trials

Runs monitor.py's judge over the trials as a stream (as fast as it can, so the judge's running
verdicts are produced exactly as they would be live), then checks each trial's first flag
against how the trial ended. With the LM cache warm from a replay, this costs nothing and
gives the same verdicts the dashboard showed.

- caught: flagged, then failed. false alarm: flagged, then passed. missed: failed unflagged.
- lead time: from the step the judge flagged to the trial's last step, in agent minutes: how
  long before a failure ends the monitor warned about it.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # monitor.py and replay.py

from monitor import LM, build
from replay import harbor_replay

import tracepress as tp


def _ts(value: str | None) -> float | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() if value else None


def main(args: argparse.Namespace) -> None:
    src = harbor_replay(args.trials, speed=None, sample=args.sample)  # as fast as possible
    outcomes, step_rows = tp.collect(build(src, args.lm)["warning_outcome"], src.steps.select("timestamp"))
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
        pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
        median = f"{statistics.median(leads):.0f} min" if leads else "–"
        return (
            f"| {name} | {len(rows)} | {n['caught']} | {n['false alarm']} | {n['missed']} | {n['clean pass']} | "
            f"{pct(n['caught'], flagged)} | {pct(n['caught'], failed)} | {median} |"
        )

    print("| Model | Trials | Caught | False alarms | Missed | Clean passes | Precision | Recall | Median lead |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in sorted(by_model):
        print(line(name, by_model[name]))
    print(line("**All**", [r for rows in by_model.values() for r in rows]))
    print(tp.last_run())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory")
    parser.add_argument("--sample", type=int, help="only the first N trials of each task for each model")
    parser.add_argument("--lm", default=LM, help="the judge's model")
    main(parser.parse_args())
