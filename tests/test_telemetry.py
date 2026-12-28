import dataclasses
import json

import dspy
import pytest
from fakes import FuncLM

import tracepress as tp
from tracepress import lm as lm_config
from tracepress import telemetry
from tracepress.lm import RunStats

SECRET = "zz_secret_zz"


@pytest.fixture
def sent(monkeypatch, tmp_path):
    """Telemetry switched on, with sends captured instead of hitting the network."""
    events = []
    tp.configure(telemetry=True)
    monkeypatch.setattr(telemetry, "POSTHOG_API_KEY", "phc_test")
    monkeypatch.setattr(telemetry, "_automated", lambda: False)
    monkeypatch.setattr(telemetry, "_send", events.append)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("TRACEPRESS_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(name, raising=False)
    yield events
    for thread in telemetry._pending:
        thread.join()


def _wait():
    for thread in telemetry._pending:
        thread.join()


def secret_table():
    rows = [tp.Row(((f"{SECRET}_task", f"{SECRET}_{i}"),), {f"{SECRET}_col": f"{SECRET} value {i}"}) for i in range(3)]
    return tp.from_rows(rows).lm_map(
        f"{SECRET}_col -> {SECRET}_out",
        instructions=f"Classify {SECRET}.",
        lm=FuncLM(lambda f: {f"{SECRET}_out": "x"}),
    )


def test_one_event_per_run_with_counts(sent, harbor_dir):
    src = tp.read.harbor(harbor_dir)
    notes = (
        src.steps.join(src.trials, on="trial", columns=["reward"])
        .filter(lambda r: r.reward is None or r.reward < 1)
        .lm_map("source, message -> digest", lm=FuncLM(lambda f: {"digest": "d"}))
    )
    per_trial = notes.group_by("trial").lm_reduce("digest -> summary", lm=FuncLM(lambda f: {"summary": "s"}))
    per_trial._node.pipeline = "example.pipeline"
    per_trial.collect()
    _wait()
    (event,) = sent
    assert event["event"] == "run_completed" and event["api_key"] == "phc_test"
    props = event["properties"]
    # alpha__2 is the only failed trial with a trajectory: 3 step maps, then 1 trial reduce.
    assert props["calls"] == 4 and props["ok"] and props["error_type"] is None
    assert props["llm_calls_by_op"] == {"lm_map": 3, "lm_reduce": 1}
    assert props["ops"] == {"join": 1, "filter": 1, "lm_map": 1, "lm_reduce": 1}
    assert props["sources"] == ["harbor"] and props["pipelines"] == ["example.pipeline"]
    assert props["models"][0]["gateway"] == "custom" and props["primary_model"] == "custom:custom"
    assert props["$process_person_profile"] is False and props["$geoip_disable"] is True


def test_nothing_private_is_sent(sent, monkeypatch):
    with pytest.raises(RuntimeError):
        tp.from_rows([tp.Row((("row", 0),), {"x": SECRET})]).map(
            lambda r: (_ for _ in ()).throw(RuntimeError(SECRET))
        ).collect()
    secret_table().collect()
    monkeypatch.setenv("PORTKEY_API_KEY", "pk-test")
    stats = RunStats()
    stats.record(tp.LM(f"portkey:{SECRET}/gpt-5"), "lm_map", 1.0, 10, 5, ok=True, cached=False)
    stats.record(tp.LM(f"openai/ft:gpt-4o-mini:{SECRET}::abc"), "lm_map", 1.0, 10, 5, ok=True, cached=False)
    telemetry.report(stats, [])
    _wait()
    assert len(sent) == 3
    assert SECRET not in json.dumps(sent)
    assert sent[0]["properties"]["error_type"] == "RuntimeError"
    models = {(m["gateway"], m["model"]) for m in sent[2]["properties"]["models"]}
    assert models == {("portkey", "gpt-5"), ("litellm", "openai/ft:gpt-4o-mini")}


def test_user_exception_types_are_not_named(sent):
    class AcmeInternalError(Exception):
        pass

    with pytest.raises(AcmeInternalError):
        tp.from_rows([tp.Row((("row", 0),), {})]).map(lambda r: (_ for _ in ()).throw(AcmeInternalError())).collect()
    _wait()
    assert sent[0]["properties"]["error_type"] == "other" and sent[0]["properties"]["ok"] is False


def test_cache_and_cost_accounting():
    lm = dspy.LM("openrouter/openai/gpt-6-luna")
    stats = RunStats()
    stats.record(lm, "lm_map", 1.0, 1_000_000, 1_000_000, ok=True, cached=False)
    stats.record(lm, "lm_map", 0.0, 0, 0, ok=True, cached=True)
    assert stats.cost_usd == pytest.approx(0.60)  # the DSPy cache hit is free
    unknown = dspy.LM("openai/acme-unreleased-model")
    stats.record(unknown, "lm_reduce", 1.0, 100, 10, ok=True, cached=False)
    assert stats.unpriced_calls == 1 and stats.by_model["openai/acme-unreleased-model"].cost_usd is None
    assert stats.by_op == {"lm_map": 2, "lm_reduce": 1}
    assert "cost=$0.600000 (+1 unpriced calls)" in repr(stats)
    stats.record(unknown, "lm_reduce", 1.0, 100, 10, ok=True, cached=False, reported_cost=0.25)
    assert stats.unpriced_calls == 1 and stats.cost_usd == pytest.approx(0.85)


def test_disk_cache_hits_report_the_tokens_they_saved(sent, monkeypatch):
    """A call DSPy's cache answers is free, but its original tokens are still counted, as cached."""
    from dspy.clients.cache import Cache
    from dspy.lm15 import Usage

    monkeypatch.setattr(dspy, "cache", Cache(enable_disk_cache=False, enable_memory_cache=True, disk_cache_dir=None))
    monkeypatch.setattr(lm_config._config, "prices", {**lm_config._config.prices, "func": (1.00, 1.00)})

    class CachedLM(FuncLM):
        def __init__(self, fn):
            super().__init__(fn)
            self._cache_responses = True

        def _answer(self, request):
            usage = Usage(input_tokens=40, output_tokens=7, total_tokens=47)
            return dataclasses.replace(super()._answer(request), usage=usage)

    lm = CachedLM(lambda f: {"out": "x"})
    table = tp.from_rows([tp.Row((("row", i),), {"x": f"cache test {i}"}) for i in range(3)]).lm_map("x -> out", lm=lm)

    table.collect()
    first = tp.last_run()
    assert (first.prompt_tokens, first.cached_prompt_tokens) == (120, 0)
    table.collect()
    second = tp.last_run()
    assert lm.calls == 3  # the second run sent no requests
    assert (second.prompt_tokens, second.completion_tokens, second.cost_usd) == (0, 0, 0)
    assert (second.cached_prompt_tokens, second.cached_completion_tokens) == (120, 21)
    assert second.by_model["func"].cached_prompt_tokens == 120
    assert "cached_prompt_tokens=120, cached_completion_tokens=21" in repr(second)

    _wait()
    props = sent[-1]["properties"]
    assert (props["cached_prompt_tokens"], props["cached_completion_tokens"]) == (120, 21)
    assert props["models"][0]["cached_completion_tokens"] == 21
    assert not {"cost_usd", "unpriced_calls", "cached_calls"} & set(props)
    assert all("cost_usd" not in m for m in props["models"])


@pytest.mark.parametrize("env", [{"TRACEPRESS_TELEMETRY": "0"}, {"TRACEPRESS_TELEMETRY": "off"}, {"DO_NOT_TRACK": "1"}])
def test_opt_out_env(sent, monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    secret_table().collect()
    _wait()
    assert sent == []


def test_opt_out_configure_and_automation(sent, monkeypatch):
    tp.configure(telemetry=False)
    secret_table().collect()
    tp.configure(telemetry=True)
    monkeypatch.setattr(telemetry, "_automated", lambda: True)
    secret_table().collect()
    monkeypatch.setattr(telemetry, "_automated", lambda: False)
    monkeypatch.setattr(telemetry, "POSTHOG_API_KEY", "")
    secret_table().collect()
    _wait()
    assert sent == []


def test_ci_and_pytest_are_detected(monkeypatch):
    assert telemetry._automated()  # pytest sets PYTEST_CURRENT_TEST
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    for name in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    assert not telemetry._automated()
    monkeypatch.setenv("CI", "true")
    assert telemetry._automated()


def test_debug_prints_and_does_not_send(sent, monkeypatch, capsys):
    monkeypatch.setenv("TRACEPRESS_TELEMETRY", "debug")
    secret_table().collect()
    _wait()
    assert sent == []
    printed = capsys.readouterr().err
    assert "[tracepress telemetry, not sent]" in printed and '"calls": 3' in printed


def _one_of_each_event():
    telemetry.report(RunStats(), [])
    telemetry.report_optimize(optimizer="gepa", step_op="lm_map", metric="column", n_labels=1, n_val=1, budget=1,
                              seconds=0.0)
    telemetry.report_server_started(local=True, token=False, retain=False, default_lm=False)
    telemetry.report_pipeline_registered(secret_table()._node, replaced=False)
    _wait()


def test_every_event_overrides_the_client_ip(sent, monkeypatch, capsys):
    _one_of_each_event()
    assert {e["event"]: e["properties"]["$ip"] for e in sent} == {
        "run_completed": "127.0.0.1", "optimize_completed": "127.0.0.1",
        "server_started": "127.0.0.1", "pipeline_registered": "127.0.0.1"}
    monkeypatch.setenv("TRACEPRESS_TELEMETRY", "debug")
    capsys.readouterr()
    _one_of_each_event()
    printed = capsys.readouterr().err.splitlines()
    assert len(printed) == 4 and all('"$ip": "127.0.0.1"' in line for line in printed)


def test_install_id_is_created_once_with_a_notice(sent, capsys, tmp_path):
    secret_table().collect()
    secret_table().collect()
    _wait()
    assert sent[0]["distinct_id"] == sent[1]["distinct_id"]
    assert capsys.readouterr().err.count("TRACEPRESS_TELEMETRY=0") == 1
    state = json.loads((tmp_path / "config" / "tracepress" / "telemetry.json").read_text())
    assert state["install_id"] == sent[0]["distinct_id"]


def test_send_never_raises(monkeypatch):
    monkeypatch.setenv("TRACEPRESS_TELEMETRY_HOST", "http://127.0.0.1:9")  # nothing listens here
    telemetry._send({"event": "x"})
    monkeypatch.setattr(telemetry, "payload", lambda *a: 1 / 0)
    monkeypatch.setattr(telemetry, "mode", lambda: "on")
    stats = RunStats()
    stats.record(dspy.LM("openai/gpt-5"), "lm_map", 1.0, 10, 5, ok=True, cached=False)
    telemetry.report(stats, [])


def test_runs_that_only_read_a_source_send_nothing(sent, harbor_dir):
    src = tp.read.atif(harbor_dir / "trials" / "alpha__1" / "agent" / "trajectory.json")
    assert len(src.table("steps").collect()) > 0
    src.table("steps").to_pandas()
    _wait()
    assert sent == []
    src.table("steps").map(lambda r: {"n": 1}, columns={"n": int}).collect()  # an operator: reported
    _wait()
    (props,) = _events(sent, "run_completed")
    assert props["sources"] == ["atif"] and props["ops"] == {"map": 1}


def test_a_failed_read_is_still_reported(sent, tmp_path):
    bad = tmp_path / "trajectory.json"
    bad.write_text("not json")
    with pytest.raises(json.JSONDecodeError):
        tp.read.atif(bad).table("steps").collect()
    _wait()
    (props,) = _events(sent, "run_completed")
    assert props["ok"] is False and props["error_type"] == "JSONDecodeError" and props["ops"] == {}


def _events(sent, name):
    return [e["properties"] for e in sent if e["event"] == name]


def test_rerun_and_lineage_are_counted(sent, harbor_dir):
    src = tp.read.harbor(harbor_dir)
    per_task = src.trials.group_by("task").reduce(lambda rs: {"n": len(rs)}, columns={"n": int})
    per_task.rerun(edit={("trial", "alpha__2"): {"reward": 1.0}}).collect(lineage=True)
    _wait()
    (props,) = _events(sent, "run_completed")
    assert props["ops"]["edit"] == 1 and "other" not in props["ops"]
    assert props["lineage"] is True


def test_optimize_sends_one_event_for_the_whole_search(sent, harbor_dir):
    import pandas as pd
    from test_optimize import TRUTH, InstructionLM, Reflector, detector

    labels = pd.DataFrame({"trial": list(TRUTH), "doom_loop": list(TRUTH.values())})
    tuned = detector(tp.read.harbor(harbor_dir), InstructionLM(lambda f: {})).optimize(
        labels, metric="doom_loop", budget=20, reflection_lm=Reflector()
    )
    _wait()
    assert _events(sent, "run_completed") == []  # GEPA's runs inside don't report one by one
    (props,) = _events(sent, "optimize_completed")
    report = tuned.optimize_report
    assert props["ok"] and props["optimizer"] == "gepa" and props["step_op"] == "lm_reduce"
    assert props["metric"] == "column" and props["n_labels"] == 3 and props["budget"] == 20
    assert props["prompts_tried"] == report.tried and props["prompts_kept"] == report.candidates
    assert props["lm_calls"] == report.lm_calls
    assert "val_before" not in props and "val_after" not in props  # never the held-out scores
    assert "GOOD" not in json.dumps(props) and "loop" not in json.dumps(props)  # never the prompts
    tuned.collect()
    _wait()
    assert len(_events(sent, "run_completed")) == 1  # runs after it report as usual


def test_server_reports_start_registration_and_its_source(sent):
    from test_server import STEPS, echo

    from tracepress.server.app import serve_in_thread

    srv = serve_in_thread()
    try:
        client = tp.connect(srv.address)
        client.declare({"steps": STEPS})
        summaries = client.source.steps.lm_map("message -> summary", lm=echo(summary="s"))
        client.register(name="summaries", pipeline=summaries)
        client.register(name="summaries", pipeline=summaries)  # again: replaces it
    finally:
        srv.stop()
    _wait()
    (started,) = _events(sent, "server_started")
    assert started["local"] and not started["token"] and not started["retain"]
    first, second = _events(sent, "pipeline_registered")
    assert first["ops"] == {"lm_map": 1} and not first["replaced"] and second["replaced"]
    runs = _events(sent, "run_completed")
    assert runs and all(r["sources"] == ["server"] for r in runs)  # each pipeline reports when it stops
    # Stopping a live pipeline is how it ends, not a failure.
    assert all(r["server"] and r["ok"] and r["ended"] == "stopped" and r["error_type"] is None for r in runs)


def test_sinks_report_their_kinds_not_their_endpoints(sent):
    from test_sinks import Recording, trial_row

    rows = [trial_row("t", "a", 1)]
    tp.from_rows(rows).to(Recording())
    telemetry.report_sinks(
        [
            tp.sinks.otlp("http://secret-host:4318"),
            tp.sinks.grafana("http://secret-grafana:4318", api_key="secret-g-key"),
            tp.sinks.datadog("http://secret-dd:4318", api_key="secret-dd-key"),
            tp.sinks.langfuse("http://secret-lf:3000", public_key="pk-secret", secret_key="sk-secret"),
            Recording(),
        ],
        server=True,
    )
    _wait()
    local, remote = _events(sent, "sinks_used")
    assert local["sinks"] == {"custom": 1} and not local["server"]
    assert remote["sinks"] == {"otlp": 1, "grafana": 1, "datadog": 1, "langfuse": 1, "custom": 1} and remote["server"]
    payload = json.dumps(remote)
    assert "secret" not in payload


def test_finished_sends_are_forgotten(sent):
    stats = RunStats()
    stats.record(dspy.LM("openai/gpt-5"), "lm_map", 1.0, 10, 5, ok=True, cached=False)
    for _ in range(5):
        telemetry.report(stats, [])
        _wait()
    assert len(sent) == 5
    assert len(telemetry._pending) == 1  # only the latest; the rest finished before it started


def test_local_runs_are_not_server_runs(sent):
    secret_table().collect()
    _wait()
    (run,) = _events(sent, "run_completed")
    assert not run["server"] and run["ended"] == "completed" and run["run_id"] and run["progress_events"] == 0


def test_a_stopped_run_is_not_a_failure(sent):
    stats = RunStats()
    stats.record(dspy.LM("openai/gpt-5"), "lm_map", 1.0, 10, 5, ok=True, cached=False)
    telemetry.report(stats, [], error=KeyboardInterrupt())
    telemetry.report(stats, [], error=ValueError("boom"))
    _wait()
    stopped, failed = _events(sent, "run_completed")
    assert stopped["ok"] and stopped["ended"] == "stopped" and stopped["error_type"] is None
    assert not failed["ok"] and failed["ended"] == "failed" and failed["error_type"] == "ValueError"


def test_long_runs_report_progress_and_the_events_add_up(sent, monkeypatch):
    import time

    monkeypatch.setenv("TRACEPRESS_TELEMETRY_PROGRESS_S", "0.01")

    def slow(fields):
        time.sleep(0.03)
        return {"out": "x"}

    rows = [tp.Row((("task", f"t{i}"),), {"text": "hi"}) for i in range(8)]
    tp.from_rows(rows).lm_map("text -> out", lm=FuncLM(slow)).collect(max_concurrency=1)
    _wait()
    progress, (done,) = _events(sent, "run_progress"), _events(sent, "run_completed")
    assert progress and done["progress_events"] == len(progress)
    assert {p["run_id"] for p in progress} == {done["run_id"]}
    assert all("ok" not in p and "ended" not in p and p["calls"] > 0 for p in progress)
    events = [*progress, done]
    assert sum(e["calls"] for e in events) == 8
    assert sum(e["prompt_tokens"] for e in events) == 8 and sum(e["completion_tokens"] for e in events) == 8
    assert sum(m["calls"] for e in events for m in e["models"]) == 8
    assert done["primary_model"] == "custom:custom"  # over the whole run, though its last share may be small


def test_idle_runs_send_no_progress(sent, monkeypatch):
    import asyncio

    monkeypatch.setenv("TRACEPRESS_TELEMETRY_PROGRESS_S", "0.01")
    stats = RunStats()
    report = telemetry.RunReport(stats, [])

    async def idle():
        beat = asyncio.ensure_future(report.heartbeat())
        await asyncio.sleep(0.05)
        beat.cancel()

    asyncio.run(idle())
    _wait()
    assert not _events(sent, "run_progress")


def test_sinks_report_rows_written_when_they_close(sent):
    from test_sinks import Broken, Recording, trial_row

    rows = [trial_row("t", "a", 1), trial_row("t", "b", 1)]
    with pytest.raises(tp.sinks.SinkError):
        tp.from_rows(rows).to(Recording(), Broken())
    _wait()
    (closed,) = _events(sent, "sinks_closed")
    assert closed["sinks"] == {"custom": 2} and closed["failed"] == {"custom": 1}
    assert closed["rows_written"] == 2 and closed["write_errors"] == 1 and not closed["server"]
