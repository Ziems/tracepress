import json
import sqlite3
from contextlib import closing

import pytest

import tracepress as tp
from tracepress.adapters.atif import IMAGE_PLACEHOLDER
from tracepress.rows import Closed


def ts(second):
    return f"2026-01-01T00:00:{second:02d}Z"


@pytest.fixture
def t3_db(tmp_path):
    path = tmp_path / "userdata" / "statev2.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE orchestration_v2_projection_runs (
                run_id TEXT PRIMARY KEY, thread_id TEXT, ordinal INTEGER, provider TEXT,
                status TEXT, requested_at TEXT, completed_at TEXT, payload_json TEXT
            );
            CREATE TABLE orchestration_v2_projection_messages (
                message_id TEXT PRIMARY KEY, thread_id TEXT, role TEXT, created_at TEXT, payload_json TEXT
            );
            CREATE TABLE orchestration_v2_projection_turn_items (
                turn_item_id TEXT PRIMARY KEY, thread_id TEXT, run_id TEXT, ordinal INTEGER,
                type TEXT, status TEXT, updated_at TEXT, payload_json TEXT
            );
        """)

        def add_run(run, thread, ordinal, status, requested, finished, **payload):
            db.execute(
                "INSERT INTO orchestration_v2_projection_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run, thread, ordinal, "codex", status, ts(requested), ts(finished), json.dumps(payload)),
            )

        def add_item(run, thread, ordinal, kind, status="completed", **payload):
            db.execute(
                "INSERT INTO orchestration_v2_projection_turn_items VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (f"{run}-{ordinal}", thread, run, ordinal, kind, status, ts(ordinal + 1), json.dumps(payload)),
            )

        add_run(
            "r1",
            "t1",
            1,
            "completed",
            0,
            8,
            startedAt=ts(1),
            userMessageId="m1",
            modelSelection={"model": "example-model"},
        )
        add_run("r2", "t1", 2, "failed", 10, 12, userMessageId="m2")
        add_run("r3", "t2", 1, "cancelled", 15, 16)
        db.executemany(
            "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, ?, ?, ?)",
            [
                ("m1", "t1", "user", ts(0), json.dumps({"text": "Read the diagram."})),
                ("m2", "t1", "user", ts(10), json.dumps({"text": "Try again."})),
            ],
        )
        add_item("r1", "t1", 7, "assistant_message", text="The diagram is a square.")
        add_item(
            "r1",
            "t1",
            1,
            "user_message",
            messageId="m1",
            text="Read the diagram.",
            startedAt=ts(0),
            attachments=[{"type": "image", "data": "omitted-attachment"}],
        )
        add_item("r1", "t1", 2, "reasoning", text="Inspect the file.")
        add_item(
            "r1",
            "t1",
            4,
            "dynamic_tool",
            toolName="preview",
            input={"path": "diagram.png"},
            output=[{"type": "image", "data": "omitted-image"}, {"type": "text", "text": "square"}],
        )
        add_item("r1", "t1", 5, "command_execution", input="check", output="Exited with an error", exitCode=1)
        add_item("r2", "t1", 11, "error", status="failed", failure={"message": "Provider unavailable"})
    return path


def test_t3_runs(t3_db, monkeypatch):
    monkeypatch.setenv("T3CODE_HOME", str(t3_db.parent.parent))
    src = tp.read.t3()
    runs = src.runs.collect()
    assert [r.key for r in runs] == [
        (("thread", "t1"), ("run", "r1")),
        (("thread", "t1"), ("run", "r2")),
        (("thread", "t2"), ("run", "r3")),
    ]
    first, failed, empty = runs
    assert (first.prompt, first.agent, first.model, first.status, first.succeeded) == (
        "Read the diagram.",
        "codex",
        "example-model",
        "completed",
        True,
    )
    assert (first.run_ordinal, first.started_at, first.finished_at) == (1, ts(1), ts(8))
    assert (failed.prompt, failed.status, failed.succeeded, failed.error) == (
        "Try again.",
        "failed",
        False,
        "Provider unavailable",
    )
    assert (empty.prompt, empty.status, empty.succeeded) == (None, "cancelled", False)
    assert [r.run for r in tp.read.t3(t3_db, thread_id="t2").runs.collect()] == ["r3"]
    assert tp.read.t3(t3_db, thread_id="t2").steps.collect() == []


def test_t3_steps_and_calls(t3_db):
    src = tp.read.t3(t3_db, thread_id="t1")
    steps = src.steps.collect()
    assert [(s.run, s.step, s.source, s.message) for s in steps] == [
        ("r1", 1, "user", "Read the diagram."),
        ("r1", 2, "agent", None),
        ("r1", 3, "agent", None),
        ("r1", 4, "agent", None),
        ("r1", 5, "agent", "The diagram is a square."),
        ("r2", 1, "user", "Try again."),
        ("r2", 2, "system", None),
    ]
    assert (steps[0].agent, steps[0].model_name, steps[0].timestamp) == ("codex", "example-model", ts(0))
    assert steps[1].reasoning == "Inspect the file."
    assert steps[2].tool_calls == [
        {
            "id": "r1-4",
            "name": "preview",
            "arguments": {"path": "diagram.png"},
            "result": f"{IMAGE_PLACEHOLDER}\nsquare",
            "is_error": False,
        },
    ]
    assert steps[-1].error == steps[-1].observation == "Provider unavailable"

    calls = src.tool_calls.collect()
    assert [(c.key[-2:], c.name, c.is_error) for c in calls] == [
        ((("step", 3), ("call", 0)), "preview", False),
        ((("step", 4), ("call", 0)), "command_execution", True),
    ]
    assert (calls[0].result, calls[0].timestamp) == (f"{IMAGE_PLACEHOLDER}\nsquare", ts(5))
    assert calls[1].arguments == {"input": "check"}


@pytest.mark.parametrize("table", ["steps", "tool_calls"])
def test_t3_replay_matches_batch(t3_db, table):
    src = tp.read.t3(t3_db)

    def counts(adapter, level):
        grouped = adapter.table(table).group_by(level)
        return grouped.reduce(lambda rows: {"n": len(rows)}, columns={"n": int}).collect()

    for level in ("thread", "run"):
        batch = counts(src, level)
        for seed in range(3):
            live = tp.replay(src, seed=seed, shuffle_within=4, duplicates=0.3)
            assert counts(live, level) == batch


@pytest.mark.asyncio
async def test_t3_closes_empty_run(t3_db):
    src = tp.read.t3(t3_db, thread_id="t2")
    assert [event async for event in src.events("steps")] == [
        Closed((("thread", "t2"), ("run", "r3"))),
        Closed((("thread", "t2"),)),
    ]


def test_t3_rejects_missing_or_unrelated_database(tmp_path):
    path = tmp_path / "statev2.sqlite"
    with pytest.raises(FileNotFoundError):
        tp.read.t3(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE unrelated (id TEXT)")
    with pytest.raises(ValueError):
        tp.read.t3(path)
