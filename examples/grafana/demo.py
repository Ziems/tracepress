"""Send TracePress results to Grafana: evaluations land inside the agent traces they're about.

    cd examples/grafana && docker compose up -d --build
    uv run python examples/grafana/demo.py            # about 3 minutes of agent runs; Ctrl-C stops early

What it does:
1. Plays a small fleet of coding agents (three models, five tasks). Each run is exported as an
   OpenTelemetry trace (GenAI semantic conventions) to two places, as you'd set up an agent:
   Grafana's collector, and a `tp.watch.otlp()` receiver that streams into `tracepress serve`.
   Some runs finish, some loop on the same tool call, some fail; the smaller models do worse.
2. Registers pipelines on the server, each with an OTLP sink pointed at the collector:
   - `trace-health`: plain Python, no API key needed. A verdict, score and reason per run.
   - `stuck-monitor`: an LM fold over each run's steps, if OPENROUTER_API_KEY is set.
3. Waits for the sinks to catch up, then prints where to look in Grafana.
"""

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter

import tracepress as tp

COLLECTOR_FROM_HOST = "http://localhost:4318"  # where the agents send their own traces
COLLECTOR_FROM_SERVER = "http://lgtm:4318"  # where the server's sinks send results (compose network)

TASKS = [
    "Fix the failing login test.",
    "Add a --verbose flag to the CLI.",
    "Rename the config loader.",
    "Bump the HTTP client and fix the breakage.",
    "Add pagination to the users endpoint.",
]
# How each model's runs tend to go: healthy, loops, fails.
MODELS = {"atlas-large": (0.8, 0.12, 0.08), "atlas-mini": (0.55, 0.3, 0.15), "orbit-7b": (0.4, 0.25, 0.35)}
TOOLS = ["read_file", "edit_file", "run_tests", "grep", "list_dir"]
MS = 10**6


# --- Synthetic agent runs ----------------------------------------------------------------------


def _attr(key, value):
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value}}


def _span(trace, sid, parent, name, start, end, error=None, **attrs):
    return {
        "traceId": trace,
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "kind": 1,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(end),
        "attributes": [_attr(k, v) for k, v in attrs.items()],
        "status": {"code": 2, "message": error} if error else {"code": 1},
    }


def _messages(role, text=None, call=None):
    parts = [{"type": "text", "content": text}] if text else []
    if call:
        parts.append({"type": "tool_call", "id": call[0], "name": call[1], "arguments": call[2]})
    return json.dumps([{"role": role, "parts": parts}])


def agent_run(rng: random.Random) -> list[dict]:
    """One agent run that ends now: an invoke_agent root, then chat + tool span pairs."""
    model = rng.choice(list(MODELS))
    task = rng.choice(TASKS)
    story = rng.choices(["healthy", "loops", "fails"], MODELS[model])[0]
    if story == "loops":
        tool = rng.choice(["run_tests", "grep", "read_file"])
        calls = [(tool, {"path": "tests/"})] * rng.randint(3, 6)
    elif story == "fails":
        calls = [(rng.choice(TOOLS), {"path": f"src/{n}.py"}) for n in range(rng.randint(1, 3))]
        calls.append((rng.choice(TOOLS), {"path": "config.yaml"}))  # this one fails
    else:
        calls = [(rng.choice(TOOLS), {"path": f"src/{n}.py"}) for n in range(rng.randint(2, 5))]

    trace = f"{rng.getrandbits(128):032x}"
    ids = iter(f"{rng.getrandbits(64):016x}" for _ in range(100))
    root = next(ids)
    slow = {"atlas-large": 1.6, "atlas-mini": 0.7, "orbit-7b": 0.5}[model]
    plan = []  # (kind, duration in ms, details)
    for n, (tool, args) in enumerate(calls):
        plan.append(("chat", int(rng.uniform(300, 1200) * slow), (n, tool, args)))
        plan.append(("tool", int(rng.uniform(20, 900)), (n, tool, args)))
    total = sum(d + 50 for _, d, _ in plan) + 100
    end = time.time_ns()
    clock = start = end - total * MS
    spans = []
    for kind, duration, (n, tool, args) in plan:
        clock += 50 * MS
        call_id = f"call_{n}"
        if kind == "chat":
            spans.append(
                _span(
                    trace,
                    next(ids),
                    root,
                    f"chat {model}",
                    clock,
                    clock + duration * MS,
                    **{
                        "gen_ai.operation.name": "chat",
                        "gen_ai.request.model": model,
                        "gen_ai.usage.input_tokens": 800 + 300 * n + rng.randint(0, 200),
                        "gen_ai.usage.output_tokens": rng.randint(20, 120),
                        "gen_ai.input.messages": _messages("user", task if n == 0 else "Continue."),
                        "gen_ai.output.messages": _messages("assistant", f"Calling {tool}.", (call_id, tool, args)),
                    },
                )
            )
        else:
            failed = story == "fails" and n == len(calls) - 1
            result = "No such file" if failed else ("1 failed, 12 passed" if story == "loops" else "ok")
            spans.append(
                _span(
                    trace,
                    next(ids),
                    root,
                    f"execute_tool {tool}",
                    clock,
                    clock + duration * MS,
                    error="FileNotFoundError" if failed else None,
                    **{
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": tool,
                        "gen_ai.tool.call.id": call_id,
                        "gen_ai.tool.call.result": result,
                    },
                )
            )
        clock += duration * MS
    root_span = _span(
        trace,
        root,
        None,
        "invoke_agent coder",
        start,
        end,
        error="gave up" if story == "fails" else None,
        **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "coder", "gen_ai.request.model": model},
    )
    return [root_span, *spans]


def export(url: str, spans: list[dict], retries: int = 20) -> None:
    resource = {"attributes": [_attr("service.name", "demo-agent")]}
    body = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": {"name": "demo"}, "spans": spans}]}]}
    req = urllib.request.Request(f"{url}/v1/traces", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(retries):
        try:
            urllib.request.urlopen(req, timeout=10).close()
            return
        except (urllib.error.URLError, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(0.5)  # e.g. the receiver isn't listening yet


# --- Pipelines ---------------------------------------------------------------------------------

HEALTH_COLUMNS = {
    "verdict": str,
    "why": str,
    "score": float,
    "task": str,
    "model": str,
    "tool_calls": int,
    "errors": int,
}


def health(steps) -> dict:
    """Per run, no LM: a verdict from repeated tool calls and failed ones, plus what and who it was."""
    calls = [c for s in steps for c in s.tool_calls or []]
    errors = sum(1 for s in steps if s.get("error")) + sum(1 for c in calls if c.get("is_error"))
    repeats = Counter((c.get("name"), json.dumps(c.get("arguments"), sort_keys=True)) for c in calls)
    (tool, _), times = repeats.most_common(1)[0] if repeats else ((None, None), 0)
    user = [s.message for s in steps if s.source == "user" and s.message]
    models = Counter(s.model_name for s in steps if s.get("model_name"))
    about = {
        "task": user[0] if user else "unknown",
        "model": models.most_common(1)[0][0] if models else "unknown",
        "tool_calls": len(calls),
        "errors": errors,
    }
    if errors:
        failed = next((c.get("name") for c in calls if c.get("is_error")), "a step")
        return {"verdict": "failed", "why": f"{failed} failed", "score": 0.0, **about}
    if times >= 3:
        return {"verdict": "looping", "why": f"repeats {tool} with the same arguments", "score": 0.3, **about}
    return {"verdict": "healthy", "why": "no repeats or failures", "score": 1.0, **about}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="localhost:7700")
    parser.add_argument("--token", default=os.environ.get("TRACEPRESS_TOKEN", "demo"))
    parser.add_argument("--runs", type=int, default=90, help="agent runs to play")
    parser.add_argument("--every", type=float, default=2.0, help="seconds between runs, on average")
    parser.add_argument("--receiver-port", type=int, default=4319, help="where TracePress receives agent traces")
    parser.add_argument("--lm", default="openrouter:openai/gpt-6-luna", help="model for stuck-monitor")
    args = parser.parse_args()

    # The agents export to TracePress too: a live OTLP receiver, streamed into the server.
    client = tp.connect(args.server, token=args.token)
    streaming = client.stream(tp.watch.otlp(port=args.receiver_port, settle=1.0))
    live = client.source

    checked = live.steps.group_by("trace").reduce(health, columns=HEALTH_COLUMNS)
    sink = tp.sinks.otlp(COLLECTOR_FROM_SERVER, score="score", label="verdict", explanation="why")
    client.register(name="trace-health", pipeline=checked, sinks=[sink])
    names = ["trace-health"]

    if os.environ.get("OPENROUTER_API_KEY"):
        stuck = live.steps.group_by("trace").lm_fold(
            "progress, source, message, tool_calls: list[dict] -> progress, stuck: bool, concern",
            instructions="You are reviewing a coding agent's run step by step. Keep `progress` as a short note. "
            "Set `stuck` if it loops or makes no headway, and give a short `concern` (or 'none').",
            lm=args.lm,
        )
        sink = tp.sinks.otlp(COLLECTOR_FROM_SERVER, score="stuck", explanation="concern")
        client.register(name="stuck-monitor", pipeline=stuck, sinks=[sink])
        names.append("stuck-monitor")
    else:
        print("OPENROUTER_API_KEY isn't set, so only the no-LM pipeline runs.")

    print(f"Playing {args.runs} agent runs, one every ~{args.every:g}s. Watch http://localhost:3000 meanwhile.")
    rng = random.Random()
    try:
        for n in range(args.runs):
            spans = agent_run(rng)
            export(COLLECTOR_FROM_HOST, spans)  # to Grafana, as an instrumented agent would
            export(f"http://127.0.0.1:{args.receiver_port}", spans)  # and to TracePress
            if (n + 1) % 10 == 0:
                print(f"  {n + 1} runs")
            time.sleep(rng.uniform(0.5, 1.5) * args.every)
    except KeyboardInterrupt:
        print("stopping early")

    # Wait for the last runs to settle and the sinks to catch up.
    deadline, last = time.time() + 60, None
    while time.time() < deadline:
        time.sleep(2)
        info = {p["name"]: p for p in client.pipelines()}
        now = [(info[n]["rows"], info[n]["sinks"][0]["rows"]) for n in names]
        if now == last and all(rows == written for rows, written in now):
            break
        last = now
    streaming.stop()
    for name in names:
        print(json.dumps(info[name]))
    print("\nDashboard: http://localhost:3000/d/tracepress")


if __name__ == "__main__":
    main()
