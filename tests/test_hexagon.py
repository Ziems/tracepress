import sys
from unittest.mock import Mock

import pytest

import tracepress as tp


def head(run_id="a", state="running", last=3):
    return {"id": run_id, "state": state, "last_id": str(last), "created_at": "2026-01-01T00:00:00Z"}


def event(i, kind):
    return {
        "id": str(i),
        "type": kind,
        "data": {"result": "private", "image": "data:image/png;base64,AAAA"},
        "source_id": "private",
        "created_at": f"2026-01-01T00:00:0{i}Z",
    }


def test_finish_during_paging_does_not_change_the_snapshot():
    client = Mock()
    client.external_run.return_value = head()
    client.external_events.side_effect = [
        {"events": [event(1, "run.started"), event(2, "agent.tool_call")]},
        {"events": [event(3, "private.order"), event(4, "run.completed")]},
    ]
    source = tp.read.hexagon(["a", "a"], client=client)
    (run,) = source.table("runs").collect()
    assert run.key == (("run", "a"),)
    assert run.values == {"state": "running", "n_steps": 3, "started_at": "2026-01-01T00:00:00Z"}
    client.external_run.assert_called_once_with("a")
    client.external_events.assert_not_called()
    steps = source.table("steps").collect()
    assert [row.key for row in steps] == [(("run", "a"), ("step", i)) for i in (1, 2, 3)]
    assert [row.values["kind"] for row in steps] == ["run.started", "agent.tool_call", "custom"]
    assert steps[1].values["timestamp"] == "2026-01-01T00:00:02Z"
    assert "private" not in repr(steps) and "base64" not in repr(steps)
    client.external_events.assert_called_with("a", after="2")


def test_failed_run_and_replay_closure():
    client = Mock()
    client.external_run.side_effect = [head("a", "failed", 2), head("b", "completed", 3)]

    def events(run, *, after):
        assert after == "0"
        if run == "a":
            return {"events": [event(1, "run.started"), event(2, "run.failed")]}
        return {"events": [event(1, "run.started"), event(2, "agent.done"), event(3, "run.completed")]}

    client.external_events.side_effect = events
    source = tp.read.hexagon(["a", "b"], client=client)
    assert [r.values["state"] for r in source.table("runs").collect()] == ["failed", "completed"]

    def counts(src):
        rows = src.table("steps").group_by("run").reduce(lambda rs: {"n": len(rs)}, columns={"n": int}).collect()
        return {r.key: r.values["n"] for r in rows}

    batch = counts(source)
    assert batch == {(("run", "a"),): 2, (("run", "b"),): 3}
    for seed in range(3):
        assert counts(tp.replay(source, seed=seed, shuffle_within=4, duplicates=0.3)) == batch


@pytest.mark.parametrize("events", [[], [event(2, "run.failed")], [event(1, "run.started")] * 2])
def test_incomplete_pages_fail_before_closing(events):
    client = Mock()
    client.external_run.return_value = head()
    client.external_events.return_value = {"events": events}
    with pytest.raises(ValueError, match="Hexagon event"):
        tp.read.hexagon("a", client=client).table("steps").collect()


def test_explicit_selection_and_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "hexagon", None)
    with pytest.raises(ImportError, match="hexagon-agent-sdk"):
        tp.read.hexagon("a")
    with pytest.raises(ValueError, match="run ID"):
        tp.read.hexagon([])
    client = Mock()
    client.external_run.return_value = head("b")
    with pytest.raises(ValueError, match="header"):
        tp.read.hexagon("a", client=client)
    client.external_events.assert_not_called()
