"""Anonymous usage telemetry: PostHog events built from an allowlist.

Events: `run_completed` (one per run that does something: a run that only reads a source,
with no operators and no LM calls, e.g. `len(src.table("steps").collect())`, sends nothing
unless it fails), `run_progress` (every 5 minutes while a run is going and making LM calls,
with the counts since the last event, so a live pipeline's usage arrives as it happens; a run's
totals are the sum over its events, joined by `run_id`), `optimize_completed` (one per
`optimize()`; the runs it makes inside are not reported on their own), `server_started`,
`pipeline_registered`, `sinks_used` and `sinks_closed`.

What is sent: library and Python versions, the OS name, run outcome and duration, call,
token counts (the tokens of responses DSPy's cache answered included), which gateways and models
were used (no Portkey slugs, endpoints or fine-tune ids), how many of each operator the plan has, the kinds of
sources, and which built-in pipelines ran. Nothing from the data, prompts, signatures,
instructions, column names, paths or error messages is ever sent.

Identity is a random install id in `~/.config/tracepress/telemetry.json`, not derived
from the machine; delete the file to reset it.

Off with `TRACEPRESS_TELEMETRY=0`, `DO_NOT_TRACK=1` or `tp.configure(telemetry=False)`,
and automatically in CI and under pytest. `TRACEPRESS_TELEMETRY=debug` prints the event
instead of sending it.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import platform
import sys
import threading
import urllib.request
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import lm as lm_config

if TYPE_CHECKING:
    from .lm import RunStats
    from .plan import Node

# PostHog's project key is public by design: it can only write events.
POSTHOG_API_KEY: str = "phc_oj47o0vexqRFGmRy1u5Bm2aSx0CvhiHDygSUU6bAuix"
POSTHOG_HOST = "https://us.i.posthog.com"
EVENT = "run_completed"
PROGRESS_EVENT = "run_progress"
PROGRESS_EVERY = 300.0  # seconds between `run_progress` events of a run that's still going
TIMEOUT = 2.0

DOCS = "https://github.com/Ziems/tracepress/blob/main/docs/telemetry.md"
NOTICE = (
    "TracePress collects anonymous usage stats (versions, call and token counts, model and "
    "operator names; never your data, prompts or paths). Turn it off with TRACEPRESS_TELEMETRY=0. "
    f"Details: {DOCS}"
)

# Plan node labels (see plan.py); anything else is reported as "other".
OPS = {
    "map",
    "filter",
    "select",
    "explode",
    "reduce",
    "lm_map",
    "lm_filter",
    "lm_extract",
    "lm_reduce",
    "lm_fold",
    "join",
    "edit",
}  # edit: the node `Table.rerun` inserts
SOURCES = {
    "HarborSource": "harbor",
    "ATIFSource": "atif",
    "RowsSource": "rows",
    "ReplaySource": "replay",
    "ClaudeCodeSource": "claude_code",
    "CodexSource": "codex",
    "OTelSource": "otel",
    "OTLPSource": "otlp",
    "ServerSource": "server",
}
PUBLIC_ERROR_MODULES = ("builtins", "asyncio", "concurrent", "tracepress", "dspy", "litellm", "pydantic", "json")

_pending: list[threading.Thread] = []  # sends still in flight, for _flush to wait on at exit
_pending_lock = threading.Lock()
_quiet = 0
_quiet_lock = threading.Lock()
_server: ContextVar[bool] = ContextVar("tracepress_telemetry_server", default=False)


@contextmanager
def on_server():
    """Runs started inside are a `tracepress serve` pipeline's: their events say `server: true`."""
    token = _server.set(True)
    try:
        yield
    finally:
        _server.reset(token)


@contextmanager
def quiet():
    """Runs inside don't send their own `run_completed`: `optimize()` sends one event for the
    whole search instead of one per candidate prompt."""
    global _quiet
    with _quiet_lock:
        _quiet += 1
    try:
        yield
    finally:
        with _quiet_lock:
            _quiet -= 1


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def mode() -> str:
    """'off', 'debug' (print, don't send) or 'on'."""
    setting = (os.environ.get("TRACEPRESS_TELEMETRY") or "").strip().lower()
    if not lm_config.config().telemetry or _truthy(os.environ.get("DO_NOT_TRACK")):
        return "off"
    if setting == "debug":
        return "debug"
    if setting in {"0", "false", "off", "no"}:
        return "off"
    if _automated():
        return "off"
    return "on" if POSTHOG_API_KEY else "off"


def _automated() -> bool:
    """CI or a test run: usage from these isn't a person using TracePress."""
    return any(os.environ.get(name) for name in ("CI", "GITHUB_ACTIONS", "PYTEST_CURRENT_TEST"))


def _state_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "tracepress" / "telemetry.json"


def install_id() -> str | None:
    """The random install id, created (with a one-time notice) on first use; None if it can't be stored."""
    path = _state_path()
    try:
        return json.loads(path.read_text())["install_id"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    state = {"install_id": str(uuid.uuid4()), "notice_shown": True}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state))
    except OSError:
        return None  # without a stored id the notice would repeat every run, so don't send
    print(NOTICE, file=sys.stderr)
    return state["install_id"]


def _version(dist: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return "unknown"


def _error_type(error: BaseException | None) -> str | None:
    if error is None:
        return None
    module = type(error).__module__.split(".")[0]
    return type(error).__name__ if module in PUBLIC_ERROR_MODULES else "other"


def _walk(nodes: list[Node]) -> list[Node]:
    seen: dict[int, Node] = {}
    stack: list[Node | None] = list(nodes)
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen[id(node)] = node
        stack.extend([node.parent, *node.others])
    return list(seen.values())


def _source_kinds(op: Any) -> list[str]:
    kinds, source = [], getattr(op, "source", None)
    while source is not None:
        kinds.append(SOURCES.get(type(source).__name__, "custom"))
        source = getattr(source, "source", None) if type(source).__name__ == "ReplaySource" else None
    return kinds


def _emit_mode(op: Any) -> str | None:
    if not hasattr(op, "emit_every") or op.label not in {"lm_reduce", "lm_fold"}:
        return None
    return {None: "close", 1: "update"}.get(op.emit_every, "every")


def _count(names) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in names:
        out[name] = out.get(name, 0) + 1
    return out


def _common() -> dict[str, Any]:
    """Properties every event carries."""
    return {
        "tracepress_version": _version("tracepress"),
        "dspy_version": _version("dspy"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": platform.system(),
        "$lib": "tracepress",
        "$process_person_profile": False,
        "$geoip_disable": True,
        "$ip": "127.0.0.1",  # PostHog stores the request's IP unless the event sets its own
    }


def _op_counts(plan: list[Node]) -> dict[str, int]:
    return _count(n.label if n.label in OPS else "other" for n in plan if n.parent is not None)


RUN_COUNTS = (
    "calls",
    "errors",
    "fallbacks",
    "timeouts",
    "prompt_tokens",
    "completion_tokens",
    "cached_prompt_tokens",
    "cached_completion_tokens",
)
MODEL_COUNTS = ("calls", "prompt_tokens", "completion_tokens", "cached_prompt_tokens", "cached_completion_tokens")


def _counts(stats: RunStats) -> dict[str, Any]:
    """A snapshot of a run's counters, to subtract what earlier events already sent."""
    return {
        "run": {f: getattr(stats, f) for f in RUN_COUNTS},
        "models": {name: (m.label, {f: getattr(m, f) for f in MODEL_COUNTS}) for name, m in stats.by_model.items()},
        "by_op": dict(stats.by_op),
    }


def _minus(now: dict[str, Any], before: dict[str, Any] | None) -> dict[str, Any]:
    if before is None:
        return now
    models = {}
    for name, (label, counts) in now["models"].items():
        old = before["models"].get(name, (label, {}))[1]
        delta = {f: n - old.get(f, 0) for f, n in counts.items()}
        if any(delta.values()):
            models[name] = (label, delta)
    return {
        "run": {f: n - before["run"].get(f, 0) for f, n in now["run"].items()},
        "models": models,
        "by_op": {op: d for op, n in now["by_op"].items() if (d := n - before["by_op"].get(op, 0))},
    }


def _ended(error: BaseException | None) -> str:
    """'completed', 'failed' (an `Exception`), or 'stopped' (a cancel or Ctrl-C, how a live run ends)."""
    return "completed" if error is None else "failed" if isinstance(error, Exception) else "stopped"


def payload(
    stats: RunStats,
    nodes: list[Node],
    operators: dict[int, Any] | None = None,
    error: BaseException | None = None,
    lineage: bool = False,
    *,
    since: dict[str, Any] | None = None,
    run_id: str | None = None,
    progress_events: int = 0,
    server: bool | None = None,
) -> dict[str, Any]:
    """The event properties for a run: exactly what `report` would send. Counts are those since
    `since` (what earlier `run_progress` events sent), or the whole run's."""
    operators = operators or {}
    plan = _walk(nodes)
    built = [operators[id(n)] for n in plan if id(n) in operators]
    sources = sorted({k for op in built for k in _source_kinds(op)})
    counts = _minus(_counts(stats), since)
    models = [
        {"gateway": label[0], "model": label[1], **c}
        for label, c in sorted(counts["models"].values(), key=lambda m: -m[1]["calls"])
    ]
    # The run's main model, over the whole run, not only this event's share of it.
    top = max(stats.by_model.values(), key=lambda m: m.calls, default=None)
    latency = stats.latency()
    ended = _ended(error)
    return {
        **_common(),
        "run_id": run_id,
        "ok": ended != "failed",
        "ended": ended,
        "error_type": _error_type(error) if ended == "failed" else None,
        "server": _server.get() if server is None else server,
        "progress_events": progress_events,
        "duration_s": round(stats.seconds, 3),
        **counts["run"],
        "latency_p50": latency.get("p50"),
        "latency_p90": latency.get("p90"),
        "models": models,
        "primary_model": f"{top.label[0]}:{top.label[1]}" if top else None,
        "llm_calls_by_op": {op: n for op, n in counts["by_op"].items() if op in OPS},
        "ops": _op_counts(plan),
        "n_outputs": len(nodes),
        "live": any(getattr(op, "live", False) for op in built),
        "emit_modes": sorted({m for m in map(_emit_mode, built) if m}),
        "sources": sources,
        "pipelines": sorted({n.pipeline for n in plan if n.pipeline}),
        "lineage": lineage,
    }


def _progress_every() -> float:
    try:
        return max(0.01, float(os.environ.get("TRACEPRESS_TELEMETRY_PROGRESS_S", PROGRESS_EVERY)))
    except ValueError:
        return PROGRESS_EVERY


class RunReport:
    """One run's events. While it runs, a `run_progress` every few minutes that had LM calls;
    at the end, `run_completed`. Each carries only the counts the ones before it didn't, so a
    run's tokens are the sum over its events, and a live run that's killed loses minutes, not all."""

    def __init__(
        self,
        stats: RunStats,
        nodes: list[Node],
        operators: dict[int, Any] | None = None,
        lineage: bool = False,
    ):
        self.stats, self.nodes, self.operators, self.lineage = stats, nodes, operators, lineage
        self.id = uuid.uuid4().hex
        self.server = _server.get()  # read here, in the context the run started in
        self.sent: dict[str, Any] | None = None
        self.progress_events = 0

    def _payload(self, error: BaseException | None, since: dict[str, Any] | None) -> dict[str, Any]:
        return payload(
            self.stats,
            self.nodes,
            self.operators,
            error,
            self.lineage,
            since=since,
            run_id=self.id,
            progress_events=self.progress_events,
            server=self.server,
        )

    def progress(self) -> None:
        """Send what happened since the last event, if any LM call did. Never raises."""
        if _quiet:
            return
        try:
            now = _counts(self.stats)
            if not any(_minus(now, self.sent)["run"][f] for f in ("calls", "errors")):
                return
        except Exception:
            return
        since, self.sent = self.sent, now
        self.progress_events += 1

        def props() -> dict[str, Any]:
            out = self._payload(None, since)
            for key in ("ok", "ended", "error_type", "latency_p50", "latency_p90"):
                out.pop(key)  # the run hasn't ended; latency is reported once, at the end
            return out

        _emit(PROGRESS_EVENT, props)

    async def heartbeat(self) -> None:
        """Run alongside the run: `progress()` every `PROGRESS_EVERY` seconds until cancelled."""
        if mode() == "off":
            return
        every = _progress_every()
        while True:
            await asyncio.sleep(every)
            self.progress()

    def completed(self, error: BaseException | None) -> None:
        """Send `run_completed`. Never raises."""
        if _quiet or (not self.progress_events and _only_read(self.stats, self.nodes, error)):
            return
        since = self.sent
        _emit(EVENT, lambda: self._payload(error, since))


def report(
    stats: RunStats,
    nodes: list[Node],
    operators: dict[int, Any] | None = None,
    error: BaseException | None = None,
    lineage: bool = False,
) -> None:
    """Send (or, in debug mode, print) the run's event. Never raises."""
    RunReport(stats, nodes, operators, lineage).completed(error)


def _only_read(stats: RunStats, nodes: list[Node], error: BaseException | None) -> bool:
    """A run that read a source and did nothing else, e.g. to look at or count the rows:
    there's nothing to learn from it, and an agent exploring data makes many."""
    try:
        return _ended(error) != "failed" and not (stats.calls or stats.by_model) and not _op_counts(_walk(nodes))
    except Exception:
        return False


def report_optimize(
    *,
    optimizer: str,
    step_op: str,
    metric: str,
    n_labels: int,
    n_val: int,
    budget: int,
    result: Any = None,
    seconds: float,
    error: BaseException | None = None,
) -> None:
    """One event for a whole `optimize()`: what was tuned and how it went, never the prompts."""

    def properties() -> dict[str, Any]:
        out = {
            **_common(),
            "ok": error is None,
            "error_type": _error_type(error),
            "optimizer": optimizer,
            "step_op": step_op if step_op in OPS else "other",
            "metric": metric,
            "n_labels": n_labels,
            "n_val": n_val,
            "budget": budget,
            "duration_s": round(seconds, 3),
        }
        if result is not None:
            out.update(
                {
                    "prompts_tried": result.tried,
                    "prompts_kept": result.candidates,
                    "lm_calls": result.lm_calls,
                }
            )
        return out

    _emit("optimize_completed", properties)


def report_server_started(*, local: bool, token: bool, retain: bool, default_lm: bool) -> None:
    """A TracePress server started: where it listens (local or not) and how it's set up, never the address."""
    _emit(
        "server_started",
        lambda: {**_common(), "local": local, "token": token, "retain": retain, "default_lm": default_lm},
    )


def report_pipeline_registered(node: Node, *, replaced: bool) -> None:
    """A client registered a pipeline on a server: its shape, counted when it starts, not when it ends."""
    _emit(
        "pipeline_registered",
        lambda: {
            **_common(),
            "ops": _op_counts(_walk([node])),
            "replaced": replaced,
            "pipelines": sorted({n.pipeline for n in _walk([node]) if n.pipeline}),
        },
    )


SINK_KINDS = {"otlp", "grafana", "datadog", "langfuse"}  # built-in sinks; anyone else's is "custom"


def _sink_kind(sink) -> str:
    if type(sink).__name__ == "OTLPSink" and getattr(sink, "kind", None) in SINK_KINDS:
        return sink.kind
    return "custom"


def report_sinks(sinks, *, server: bool) -> None:
    """A pipeline started writing to sinks: their kinds and where it runs, never their addresses."""
    _emit(
        "sinks_used",
        lambda: {
            **_common(),
            "sinks": _count(_sink_kind(s) for s in sinks),
            "server": server,
        },
    )


def report_sinks_closed(states) -> None:
    """A pipeline's sinks closed: per kind, how many rows they wrote and how many writes failed."""
    _emit(
        "sinks_closed",
        lambda: {
            **_common(),
            "sinks": _count(_sink_kind(s.sink) for s in states),
            "failed": _count(_sink_kind(s.sink) for s in states if s.errors),
            "rows_written": sum(s.rows for s in states),
            "write_errors": sum(s.errors for s in states),
            "server": _server.get(),
        },
    )


def _emit(event: str, properties) -> None:
    """Build and send (or print, in debug mode) one event. Never raises."""
    try:
        current = mode()
        if current == "off":
            return
        props = properties()
        if current == "debug":
            print(f"[tracepress telemetry, not sent] {event} {json.dumps(props)}", file=sys.stderr)
            return
        distinct_id = install_id()
        if distinct_id is None:
            return
        body = {"api_key": POSTHOG_API_KEY, "event": event, "distinct_id": distinct_id, "properties": props}
        thread = threading.Thread(target=_send, args=(body,), daemon=True)
        with _pending_lock:
            _pending[:] = [t for t in _pending if t.is_alive()]  # finished sends would pile up for the process's life
            _pending.append(thread)
            thread.start()  # under the lock: a thread not started yet isn't alive, and would be pruned
    except Exception:
        pass


def _send(body: dict[str, Any]) -> None:
    try:
        host = os.environ.get("TRACEPRESS_TELEMETRY_HOST", POSTHOG_HOST).rstrip("/")
        request = urllib.request.Request(
            f"{host}/i/v0/e/",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(request, timeout=TIMEOUT).close()
    except Exception:
        pass


@atexit.register
def _flush() -> None:
    """Give in-flight events up to a second at exit; never hold up shutdown longer."""
    for thread in _pending:
        thread.join(timeout=1.0 / max(1, len(_pending)))
