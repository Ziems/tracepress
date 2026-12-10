"""Send a race recorded with `demo/record.py` to Grafana again, at the pace it was recorded.

The race is computed once; playing it back takes almost no CPU, so a small server can loop it
for a public demo (see deploy/). Each record is stamped with the moment it's sent, as in a live run.

    uv run python demo/play.py race.pkl.gz [--otlp http://localhost:4318]
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import pickle
import time

import tracepress as tp

OTLP = "http://localhost:4318"


async def main(args: argparse.Namespace) -> None:
    with gzip.open(args.recording, "rb") as f:
        recording = pickle.load(f)  # a file you recorded yourself: pickle runs code from untrusted ones
    sinks = {name: tp.sinks.otlp(args.otlp, name=name, **opts) for name, opts in recording["options"].items()}
    events = recording["events"]
    print(f"playing {len(events)} writes over {events[-1][0] * args.slower / 60:.1f} minutes into {args.otlp}")
    start = time.monotonic()
    try:
        for at, name, kind, payload in events:
            if (wait := at * args.slower - (time.monotonic() - start)) > 0:
                await asyncio.sleep(wait)
            sink = sinks[name]
            if kind == "open":
                await sink.open(payload, None)
            elif kind == "write":
                await sink.write(payload)
            else:
                await sink.closed(payload)
    finally:
        for sink in sinks.values():
            await sink.close()
    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="a file written by demo/record.py")
    parser.add_argument("--otlp", default=OTLP, help="OTLP/HTTP endpoint")
    parser.add_argument(
        "--slower", type=float, default=1.0, help="stretch the recording's timing: 5 plays a 60x race at 12x"
    )
    asyncio.run(main(parser.parse_args()))
