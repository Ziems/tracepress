"""Fill the LM cache, or record a race to play on a loop (see deploy/).

    uv run python demo/record.py ../../example_harbor_jobs/tb41_models/trials --warm
    uv run python demo/record.py ../../example_harbor_jobs/tb41_models/trials race.pkl.gz --speed 60

--warm makes every LM call the replay will make, as fast as the model allows (about 15 minutes,
roughly $4), so every replay after it is free and identical. Recording runs the replay and sends it
to Grafana as monitor.py does, and also saves each write with its timing: play.py sends a
recording again with no LM calls, so a small server can loop it.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # monitor.py and replay.py

from monitor import LM, SINK_OPTIONS, build, sinks
from replay import harbor_replay

import tracepress as tp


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
    if args.warm:
        await tp.acollect(*build(harbor_replay(args.trials, speed=None, sample=args.sample), args.lm).values())
        print(tp.last_run())
        return
    if not args.out:
        sys.exit("give a file to record to, or --warm")
    outputs = build(harbor_replay(args.trials, speed=args.speed, sample=args.sample), args.lm)
    events: list = []
    start = time.monotonic()
    names = dict(zip(outputs.values(), outputs))
    recording = {
        table: Recording(sink, names[table], events, start) for table, sink in sinks(outputs, args.otlp).items()
    }
    for name, stats in zip(outputs, await tp.ato(recording)):
        print(name, stats)
    print(tp.last_run())
    with gzip.open(args.out, "wb") as f:
        pickle.dump({"options": {name: SINK_OPTIONS.get(name, {}) for name in outputs}, "events": events}, f)
    print(f"recorded {len(events)} writes to {args.out}: play them with demo/play.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", help="a Harbor trials directory")
    parser.add_argument("out", nargs="?", help="the recording to write, e.g. race.pkl.gz")
    parser.add_argument("--warm", action="store_true", help="make every LM call into the cache, send nothing")
    parser.add_argument("--speed", type=float, default=12.0, help="replay speed; 12 = five minutes per minute")
    parser.add_argument("--sample", type=int, help="only the first N trials of each task for each model")
    parser.add_argument("--otlp", default="http://localhost:4318", help="where Grafana receives OTLP")
    parser.add_argument("--lm", default=LM, help="the judge's model")
    asyncio.run(main(parser.parse_args()))
