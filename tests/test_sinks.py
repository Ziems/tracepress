"""Sinks: `table.to(...)`, the writer's dedupe/batching/isolation, and the OTLP sink."""

import asyncio
import json
import time

import pytest
from aiohttp import web
from fakes import FuncLM
from test_otel import request, semconv_trace

import tracepress as tp
from tracepress.rows import Closed, Row, RowAdded, RowUpdated
from tracepress.schema import Schema
from tracepress.server.app import serve_in_thread
from tracepress.sinks import SinkError, SinkWriter

TRIALS = Schema(("task", "trial", "step"), {"text": str, "verdict": str, "why": str, "score": float})


def trial_row(task, trial, step, **values):
    return Row((("task", task), ("trial", trial), ("step", step)), {"text": "hi", **values})


class Recording(tp.Sink):
    def __init__(self, finals_only=True):
        self.finals_only = finals_only
        self.batches, self.closes, self.done = [], [], False
        self.opened: tuple = ()  # (schema, pipeline) once opened

    async def open(self, schema, pipeline):
        self.opened = (schema, pipeline)

    async def write(self, rows):
        self.batches.append(list(rows))

    async def closed(self, prefix):
        self.closes.append(prefix)

    async def close(self):
        self.done = True

    @property
    def rows(self):
        return [r for b in self.batches for r in b]


class Broken(tp.Sink):
    async def write(self, rows):
        raise ConnectionError("down")


class FileSink(tp.Sink):
    """Writes rows as JSON lines, so a test can see what a server-side copy of it wrote."""

    def __init__(self, path):
        self.path = str(path)

    async def write(self, rows):
        with open(self.path, "a") as f:  # noqa: ASYNC230 - a tiny test write
            f.writelines(json.dumps(row.to_dict()) + "\n" for row in rows)


def test_to_writes_every_row_and_closes():
    rows = [trial_row("t", "a", 1), trial_row("t", "a", 2), trial_row("t", "b", 1)]
    sink = Recording()
    stats = tp.from_rows(rows).to(sink, name="mine")
    assert [r.key for r in sink.rows] == [r.key for r in rows]
    assert sink.opened[1] == "mine" and sink.done
    assert (("task", "t"), ("trial", "a")) in sink.closes
    assert stats == [{"sink": "recording", "rows": 3, "errors": 0, "error": None}]


def test_to_needs_a_sink():
    with pytest.raises(ValueError, match="at least one sink"):
        tp.from_rows([trial_row("t", "a", 1)]).to()
    with pytest.raises(TypeError, match="not a sink"):
        tp.from_rows([trial_row("t", "a", 1)]).to(print)


def test_writer_dedupes_and_skips_provisional_rows():
    finals, everything = Recording(), Recording(finals_only=False)
    key = (("task", "t"), ("trial", "a"), ("step", 1))

    async def go():
        async with SinkWriter([finals, everything], TRIALS) as w:
            await w.send(RowAdded(Row(key, {"text": "draft"}, final=False, version=1)))
            await w.send(RowUpdated(Row(key, {"text": "done"}, final=True, version=2)))
            await w.send(RowUpdated(Row(key, {"text": "done"}, final=True, version=2)))  # a repeat
            await w.send(RowUpdated(Row(key, {"text": "old"}, final=True, version=1)))  # out of date

    asyncio.run(go())
    assert [r.text for r in finals.rows] == ["done"]
    assert [r.text for r in everything.rows] == ["draft", "done"]


def test_writer_batches_by_count_and_writes_before_closes():
    sink = Recording()

    async def go():
        async with SinkWriter([sink], TRIALS, batch=2, every=60) as w:
            for n in range(5):
                await w.send(RowAdded(trial_row("t", "a", n)))
            await w.send(Closed((("task", "t"),)))

    asyncio.run(go())
    assert [len(b) for b in sink.batches] == [2, 2, 1]
    assert sink.closes == [(("task", "t"),)]


def test_writer_prunes_seen_on_close_and_honors_sink_batch_size():
    class Immediate(Recording):
        batch_size = 1

    sink = Immediate()

    async def go():
        async with SinkWriter([sink], TRIALS, every=60) as w:
            await w.send(RowAdded(trial_row("t", "a", 1)))
            await w.send(RowAdded(trial_row("t", "a", 2)))
            assert [len(b) for b in sink.batches] == [1, 1]  # flushed immediately via sink.batch_size
            assert len(w.states[0].seen) == 2
            await w.send(Closed((("task", "t"), ("trial", "a"))))
            assert w.states[0].seen == {}

    asyncio.run(go())


def test_writer_flushes_on_a_timer():
    sink = Recording()

    async def go():
        async with SinkWriter([sink], TRIALS, batch=100, every=0.05) as w:
            await w.send(RowAdded(trial_row("t", "a", 1)))
            await asyncio.sleep(0.2)
            assert len(sink.rows) == 1  # written before the writer closed

    asyncio.run(go())


def test_a_failing_sink_doesnt_stop_the_others():
    good = Recording()
    with pytest.raises(SinkError, match="broken: 1 failed call"):
        tp.from_rows([trial_row("t", "a", 1), trial_row("t", "a", 2)]).to(Broken(), good)
    assert len(good.rows) == 2


def test_to_writes_several_outputs_and_shares_their_lm_calls():
    lm = FuncLM(lambda f: {"label": "x"})
    labelled = tp.from_rows([trial_row("t", "a", i) for i in range(3)]).lm_map("text -> label", lm=lm)
    flagged = labelled.filter(lambda r: r.step > 0)
    every, few, extra = Recording(), Recording(), Recording()
    stats = tp.to({labelled: every, flagged: [few, extra]})
    assert lm.calls == 3  # the lm_map ran once for both outputs
    assert sum(map(len, every.batches)) == 3 and sum(map(len, few.batches)) == 2
    assert [[s["rows"] for s in out] for out in stats] == [[3], [2, 2]]
    with pytest.raises(SinkError):
        tp.to({labelled: [Broken(), Recording()]})
    with pytest.raises(ValueError, match="at least one sink"):
        tp.to({labelled: []})


# --- OTLP --------------------------------------------------------------------------------


class Collector:
    """A fake OTLP/HTTP collector: records each request; `fail` answers the first n with 503."""

    def __init__(self, fail=0):
        self.requests, self.fail = [], fail

    async def handle(self, req):
        if self.fail:
            self.fail -= 1
            return web.Response(status=503, text="busy")
        self.requests.append((req.path, await req.json(), dict(req.headers)))
        return web.json_response({})

    def spans(self):
        return [
            s
            for path, body, _ in self.requests
            if path == "/v1/traces"
            for rs in body["resourceSpans"]
            for ss in rs["scopeSpans"]
            for s in ss["spans"]
        ]

    def logs(self):
        return [
            r
            for path, body, _ in self.requests
            if path == "/v1/logs"
            for rl in body["resourceLogs"]
            for sl in rl["scopeLogs"]
            for r in sl["logRecords"]
        ]


def attrs(item):
    out = {}
    for a in item["attributes"]:
        ((kind, value),) = a["value"].items()
        out[a["key"]] = int(value) if kind == "intValue" else value
    return out


def run_with_collector(table, collector, **sink_args):
    async def go():
        app = web.Application()
        app.router.add_post("/v1/traces", collector.handle)
        app.router.add_post("/v1/logs", collector.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            sink = tp.sinks.otlp(f"http://127.0.0.1:{port}", **sink_args)
            return await table.ato(sink)
        finally:
            await runner.cleanup()

    return asyncio.run(go())


@pytest.fixture
def otel_file(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(request(semconv_trace())) + "\n")
    return path


def test_otlp_rows_join_their_own_trace(otel_file):
    collector = Collector()
    steps = tp.read.otel(otel_file).steps.map(lambda r: {"verdict": "fine"}, columns={"verdict": str})
    run_with_collector(steps, collector, name="health", label="verdict")
    spans = collector.spans()
    assert spans and all(s["traceId"] == "a" * 32 for s in spans)
    step_span_ids = {r.span_id for r in tp.read.otel(otel_file).steps.collect()}
    assert {s["parentSpanId"] for s in spans} <= step_span_ids
    first = attrs(spans[0])
    assert first["gen_ai.evaluation.name"] == "health"
    assert first["gen_ai.evaluation.score.label"] == "fine"
    assert first["tracepress.key.trace"] == "a" * 32
    assert spans[0]["events"][0]["name"] == "gen_ai.evaluation.result"


def test_otlp_semconv_attributes_and_logs():
    rows = [
        trial_row("t", "a", 1, verdict="stuck", why="looping", score=0.2, tools=["ls", "ls"]),
        trial_row("t", "a", 2, verdict="ok", why="fine", score=1, tools=[]),
        trial_row("t", "b", 1, verdict="ok", why="fine", score=True, tools=[]),
    ]
    collector = Collector()
    run_with_collector(tp.from_rows(rows), collector, score="score", label="verdict", explanation="why")
    spans, logs = collector.spans(), collector.logs()
    assert len(spans) == len(logs) == 3
    a = attrs(spans[0])
    assert a["gen_ai.evaluation.name"] == "tracepress"
    assert a["gen_ai.evaluation.score.value"] == 0.2
    assert a["gen_ai.evaluation.score.label"] == "stuck"
    assert a["gen_ai.evaluation.explanation"] == "looping"
    assert a["tracepress.tools"] == '["ls", "ls"]' and a["tracepress.key.step"] == 1
    assert attrs(spans[2])["gen_ai.evaluation.score.value"] == 1.0  # a bool score as 1.0
    # Not OTel ids: one stable trace per trial, no parent, and every span its own id.
    assert spans[0]["traceId"] == spans[1]["traceId"] != spans[2]["traceId"]
    assert len(spans[0]["traceId"]) == 32 and "parentSpanId" not in spans[0]
    assert len({s["spanId"] for s in spans}) == 3
    # Each log record carries its span's ids and the row as JSON.
    assert (logs[0]["traceId"], logs[0]["spanId"]) == (spans[0]["traceId"], spans[0]["spanId"])
    assert json.loads(logs[0]["body"]["stringValue"])["verdict"] == "stuck"
    body = collector.requests[0][1]["resourceSpans"][0]["resource"]
    assert attrs(body)["service.name"] == "tracepress"


def test_otlp_headers_signals_and_long_values(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Basic%20abc,x-org=1")
    collector = Collector()
    rows = [trial_row("t", "a", 1, why="x" * 100)]
    run_with_collector(tp.from_rows(rows), collector, signals=("logs",), headers={"x-org": "2"}, max_chars=10)
    assert [path for path, _, _ in collector.requests] == ["/v1/logs"]
    headers = collector.requests[0][2]
    assert headers["Authorization"] == "Basic abc" and headers["x-org"] == "2"
    assert attrs(collector.logs()[0])["tracepress.why"] == "x" * 9 + "…"


def test_otlp_retries_a_busy_collector():
    collector = Collector(fail=2)
    run_with_collector(tp.from_rows([trial_row("t", "a", 1)]), collector, signals=("traces",), retries=2)
    assert len(collector.spans()) == 1


def test_otlp_checks_its_columns_and_signals():
    with pytest.raises(ValueError, match="unknown field"):
        tp.from_rows([trial_row("t", "a", 1)]).select("text").to(tp.sinks.otlp(label="verdict"))
    with pytest.raises(ValueError, match="signals"):
        tp.sinks.otlp(signals=("metrics",))


def test_otlp_updates_send_rows_in_progress_as_logs():
    collector = Collector()

    async def go():
        app = web.Application()
        app.router.add_post("/v1/traces", collector.handle)
        app.router.add_post("/v1/logs", collector.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            sink = tp.sinks.otlp(f"http://127.0.0.1:{runner.addresses[0][1]}", updates=True, label="verdict")
            assert not sink.finals_only
            rows = [
                Row(trial_row("t", "a", 1).key, {"verdict": "fine"}, final=False, version=1),
                Row(trial_row("t", "a", 1).key, {"verdict": "stuck"}, final=False, version=2),
                Row(trial_row("t", "a", 1).key, {"verdict": "stuck"}, final=True, version=3),
            ]
            async with SinkWriter([sink], tp.from_rows([trial_row("t", "a", 1, verdict="x")]).schema) as writer:
                for row in rows:
                    await writer.send(RowUpdated(row))
        finally:
            await runner.cleanup()

    asyncio.run(go())
    logs, spans = collector.logs(), collector.spans()
    assert [attrs(r)["tracepress.row.version"] for r in logs] == [1, 2, 3]
    assert [attrs(r)["tracepress.row.final"] for r in logs] == [False, False, True]
    assert len(spans) == 1 and attrs(spans[0])["gen_ai.evaluation.score.label"] == "stuck"
    with pytest.raises(ValueError, match="updates"):
        tp.sinks.otlp(updates=True, signals=("traces",))


def test_otlp_endpoint_defaults(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert tp.sinks.otlp().endpoint == "http://localhost:4318"
    assert tp.sinks.otlp("http://c:4318/v1/traces").endpoint == "http://c:4318"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://alloy:4318/")
    assert tp.sinks.otlp().endpoint == "http://alloy:4318"


def test_grafana_sink_direct_and_env(monkeypatch):
    import base64

    for var in ("GRAFANA_OTLP_ENDPOINT", "GRAFANA_INSTANCE_ID", "GRAFANA_API_KEY", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)

    # Local Grafana / Alloy default (no credentials required)
    local = tp.sinks.grafana()
    assert local.kind == "grafana"
    assert local.endpoint == "http://localhost:4318"
    assert "Authorization" not in local.headers

    # Direct endpoint, instance_id, and api_key
    cloud = tp.sinks.grafana(
        "https://otlp-gateway-prod-us-central-0.grafana.net/otlp",
        instance_id="123456",
        api_key="glc_secret",
        score="score",
    )
    expected = "Basic " + base64.b64encode(b"123456:glc_secret").decode("ascii")
    assert cloud.endpoint == "https://otlp-gateway-prod-us-central-0.grafana.net/otlp"
    assert cloud.headers["Authorization"] == expected

    # Combined instance_id:token shorthand
    combined = tp.sinks.grafana(
        "https://otlp-gateway-prod-us-central-0.grafana.net/otlp",
        api_key="123456:glc_secret",
    )
    assert combined.headers["Authorization"] == expected

    # Missing instance_id for Grafana Cloud fails clearly
    with pytest.raises(ValueError, match="instance_id"):
        tp.sinks.grafana("https://otlp-gateway-prod-us-central-0.grafana.net/otlp", api_key="glc_secret")

    # Env var fallbacks
    monkeypatch.setenv("GRAFANA_OTLP_ENDPOINT", "https://otlp-gateway-prod-eu-west-0.grafana.net/otlp/")
    monkeypatch.setenv("GRAFANA_INSTANCE_ID", "999")
    monkeypatch.setenv("GRAFANA_API_KEY", "tok")
    env_sink = tp.sinks.grafana()
    assert env_sink.endpoint == "https://otlp-gateway-prod-eu-west-0.grafana.net/otlp"
    assert env_sink.headers["Authorization"] == "Basic " + base64.b64encode(b"999:tok").decode("ascii")


def test_datadog_sink_direct_and_env(monkeypatch):
    for var in ("DD_API_KEY", "DD_SITE", "DD_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)

    # Cloud intake requires api_key
    with pytest.raises(ValueError, match="DD_API_KEY"):
        tp.sinks.datadog()

    # Direct api_key + site
    dd = tp.sinks.datadog(api_key="dd_key", site="datadoghq.eu")
    assert dd.kind == "datadog"
    assert dd.endpoint == "https://otlp.datadoghq.eu"
    assert dd.headers["dd-api-key"] == "dd_key"
    assert dd.headers["compute_stats"] == "true"

    # Direct custom endpoint + api_key
    custom = tp.sinks.datadog("https://otlp.us5.datadoghq.com/v1/traces", api_key="dd_key")
    assert custom.endpoint == "https://otlp.us5.datadoghq.com"

    # Local Datadog Agent needs no api_key
    local = tp.sinks.datadog("http://localhost:4318")
    assert local.endpoint == "http://localhost:4318"
    assert "dd-api-key" not in local.headers

    # Env var fallbacks
    monkeypatch.setenv("DD_API_KEY", "env_key")
    monkeypatch.setenv("DD_SITE", "us3.datadoghq.com")
    env_dd = tp.sinks.datadog()
    assert env_dd.endpoint == "https://otlp.us3.datadoghq.com"
    assert env_dd.headers["dd-api-key"] == "env_key"


def test_langfuse_sink_direct_and_env(monkeypatch):
    import base64

    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "LANGFUSE_HOST"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY"):
        tp.sinks.langfuse()

    lf = tp.sinks.langfuse("https://us.cloud.langfuse.com", public_key="pk-lf-1", secret_key="sk-lf-2")
    assert lf.kind == "langfuse"
    assert lf.endpoint == "https://us.cloud.langfuse.com/api/public/otel"
    assert lf.signals == ("traces",)
    assert lf.headers["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-1:sk-lf-2").decode("ascii")

    # Already includes /api/public/otel -> not duplicated
    lf2 = tp.sinks.langfuse(
        "https://cloud.langfuse.com/api/public/otel/v1/traces",
        public_key="pk-lf-1",
        secret_key="sk-lf-2",
    )
    assert lf2.endpoint == "https://cloud.langfuse.com/api/public/otel"

    # Env var fallbacks
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-env")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-env")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000/")
    env_lf = tp.sinks.langfuse()
    assert env_lf.endpoint == "http://localhost:3000/api/public/otel"
    assert env_lf.headers["Authorization"] == "Basic " + base64.b64encode(b"pk-env:sk-env").decode("ascii")


def test_preset_sinks_send_auth_headers_over_http():
    import base64

    collector = Collector()

    async def go():
        app = web.Application()
        app.router.add_post("/v1/traces", collector.handle)
        app.router.add_post("/v1/logs", collector.handle)
        app.router.add_post("/api/public/otel/v1/traces", collector.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        base = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            table = tp.from_rows([trial_row("t", "a", 1, verdict="ok", score=1.0)])
            await table.ato(
                tp.sinks.grafana(base, instance_id="42", api_key="g_tok", score="score", label="verdict"),
                tp.sinks.datadog(base, api_key="dd_tok", score="score", label="verdict"),
                tp.sinks.langfuse(base, public_key="pk", secret_key="sk", score="score", label="verdict"),
            )
        finally:
            await runner.cleanup()

    asyncio.run(go())
    by_path = {}
    for path, _, hdrs in collector.requests:
        by_path.setdefault(path, []).append(hdrs)
    trace_hdrs = by_path["/v1/traces"]
    assert any(h.get("Authorization") == "Basic " + base64.b64encode(b"42:g_tok").decode() for h in trace_hdrs)
    assert any(h.get("dd-api-key") == "dd_tok" and h.get("compute_stats") == "true" for h in trace_hdrs)
    lf_hdrs = by_path["/api/public/otel/v1/traces"]
    assert len(lf_hdrs) == 1
    assert lf_hdrs[0].get("Authorization") == "Basic " + base64.b64encode(b"pk:sk").decode()


# --- On a server ----------------------------------------------------------------------------


def test_registered_pipeline_writes_to_its_sinks(tmp_path):
    out = tmp_path / "rows.jsonl"
    srv = serve_in_thread()
    try:
        client = tp.connect(srv.address)
        client.declare({"steps": Schema(("trace", "step"), {"message": str})})
        upper = client.source.steps.map(lambda r: {"loud": r.message.upper()}, columns={"loud": str})
        client.register(name="loud", pipeline=upper, sinks=[FileSink(out)])
        client.push([Row((("trace", "a"), ("step", 1)), {"message": "hi"})], table="steps")
        deadline = time.time() + 10
        while time.time() < deadline and not (out.exists() and out.read_text()):
            time.sleep(0.1)
        assert json.loads(out.read_text()) == {"trace": "a", "step": 1, "message": "hi", "loud": "HI"}
        (info,) = client.pipelines()
        assert info["sinks"] == [{"sink": "file", "rows": 1, "errors": 0, "error": None}]
        with pytest.raises(TypeError, match="not a sink"):
            client.register(name="bad", pipeline=upper, sinks=[print])  # ty: ignore[invalid-argument-type]
    finally:
        srv.stop()
