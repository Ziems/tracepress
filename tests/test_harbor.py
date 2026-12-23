import pytest

import tracepress as tp
from tracepress.sources.base import IMAGE_PLACEHOLDER


def test_trials_table(harbor_dir):
    rows = tp.read.harbor(harbor_dir).table("trials").collect()
    assert [r.trial for r in rows] == ["alpha__1", "alpha__2", "beta__1", "beta__2"]
    assert [r.reward for r in rows] == [1.0, 0.0, 1.0, 0.0]
    assert all(isinstance(r.reward, float) for r in rows)
    assert rows[0].key[:2] == (("dataset", "bench/bench"), ("task", "bench/alpha"))
    assert rows[3].exception_type == "NonZeroAgentExitCodeError"
    assert rows[0].duration_s == 60.0


def test_steps_and_tool_calls(harbor_dir):
    src = tp.read.harbor(harbor_dir)
    steps = src.table("steps").collect()
    # The crashed trial has no trajectory, so no steps.
    assert len(steps) == 9
    step = next(s for s in steps if s.trial == "alpha__1" and s.step == 2)
    assert step.agent == "claude-code"
    assert [c["result"] for c in step.tool_calls] == ["a.txt", IMAGE_PLACEHOLDER]

    calls = src.table("tool_calls").collect()
    assert len(calls) == 6
    assert calls[0].key[-1] == ("call", 0) and calls[0].name == "Bash"


def test_tests_table(harbor_dir):
    tests = tp.read.harbor(harbor_dir).table("tests").collect()
    assert len(tests) == 6
    assert {t.status for t in tests if t.trial == "alpha__2"} == {"passed", "failed"}


def test_filters(harbor_dir):
    assert len(tp.read.harbor(harbor_dir, tasks=["beta"]).trial_dirs) == 2
    assert len(tp.read.harbor(harbor_dir, tasks=["bench/alpha"]).trial_dirs) == 2
    assert len(tp.read.harbor(harbor_dir, limit=3).trial_dirs) == 3


def test_group_by_task(harbor_dir):
    trials = tp.read.harbor(harbor_dir).table("trials")
    rows = (
        trials.group_by("task")
        .reduce(lambda rs: {"pass_rate": sum(r.reward for r in rs) / len(rs)}, columns={"pass_rate": float})
        .collect()
    )
    assert [(r.task, r.pass_rate) for r in rows] == [("bench/alpha", 0.5), ("bench/beta", 0.5)]


def test_atif_reader(harbor_dir):
    src = tp.read.atif(harbor_dir / "trials" / "alpha__1" / "agent" / "trajectory.json")
    assert [r.n_steps for r in src.table("trajectories").collect()] == [3]
    assert len(src.table("steps").collect()) == 3


def test_missing_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        tp.read.harbor(tmp_path)


def test_atif_reader_jsonl(harbor_dir, tmp_path):
    trajectories = [harbor_dir / "trials" / name / "agent" / "trajectory.json" for name in ("alpha__1", "beta__1")]
    (tmp_path / "bundles").mkdir()
    bundle = tmp_path / "bundles" / "bundle.jsonl"
    bundle.write_text("\n".join(p.read_text() for p in trajectories) + "\n")
    src = tp.read.atif(bundle)
    assert [r.trajectory for r in src.table("trajectories").collect()] == ["alpha__1", "beta__1"]
    assert len(src.table("steps").collect()) == 6
    assert len(tp.read.atif(tmp_path / "bundles").table("trajectories").collect()) == 2


def test_model_from_agent_info(tmp_path):
    """A regraded job runs a placeholder agent with no model_name; agent_info still names the model."""
    import json

    from conftest import write_trial

    trials = tmp_path / "job" / "trials"
    trials.mkdir(parents=True)
    write_trial(trials, "alpha", "alpha__1", 1.0)
    result_path = trials / "alpha__1" / "result.json"
    result = json.loads(result_path.read_text())
    result["config"]["agent"] = {"name": "nop", "model_name": None}
    result["agent_info"] = {"name": "nop", "model_info": {"name": "claude-opus-5-5", "provider": "anthropic"}}
    result_path.write_text(json.dumps(result))
    (row,) = tp.read.harbor(tmp_path / "job").table("trials").collect()
    assert row.model == "claude-opus-5-5"


def test_dataset_from_regrade_lock(tmp_path):
    """A regraded trial's result has no source; lock.json keeps the original trial's."""
    import json

    from conftest import write_trial

    trials = tmp_path / "job" / "trials"
    trials.mkdir(parents=True)
    write_trial(trials, "alpha", "alpha__1", 1.0)
    result_path = trials / "alpha__1" / "result.json"
    result = json.loads(result_path.read_text())
    del result["source"]
    result_path.write_text(json.dumps(result))
    (trials / "alpha__1" / "lock.json").write_text(json.dumps({"source_trial": {"task": {"source": "bench/bench"}}}))
    (row,) = tp.read.harbor(tmp_path / "job").table("trials").collect()
    assert row.key[0] == ("dataset", "bench/bench")


def test_harbor_join_reads_each_trajectory_once(harbor_dir, monkeypatch):
    from tracepress.sources import harbor as harbor_mod

    reads = []
    orig = harbor_mod.load_json

    async def counting(path):
        if path.name == "trajectory.json":
            reads.append(path)
        return await orig(path)

    monkeypatch.setattr(harbor_mod, "load_json", counting)
    src = tp.read.harbor(harbor_dir)
    rows = src.steps.join(src.trials, on="trial").collect()
    assert len(rows) == 9
    assert len(reads) == len(set(reads)) == 3


def test_atif_directory_skips_metadata_in_files_and_bundles(tmp_path):
    import json

    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "summary.json").write_text('{"session_id": "sidecar", "score": 1}')
    (nested / "empty.json").write_text('{"session_id": "empty", "steps": []}')
    record = {"session_id": "one", "steps": [{"step_id": 1, "source": "user", "message": "hello"}]}
    (nested / "bundle.jsonl").write_text('{"event": "begin"}\n' + json.dumps(record) + '\n{"event": "end"}\n')

    src = tp.read.atif(tmp_path)
    assert sorted((r.trajectory, r.n_steps) for r in src.trajectories.collect()) == [("empty", 0), ("one", 1)]
    assert [r.message for r in src.steps.collect()] == ["hello"]
    assert not src.tool_calls.collect()


def test_atif_explicit_paths_keep_partial_documents(tmp_path):
    path = tmp_path / "partial.json"
    path.write_text('{"session_id": "partial"}')
    for selection in (path, [path], str(tmp_path / "*.json")):
        assert [r.trajectory for r in tp.read.atif(selection).trajectories.collect()] == ["partial"]


def test_atif_v2_jsonl_reader(tmp_path):
    import json

    atif_v2 = tmp_path / "sample.atif.jsonl"
    records = [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
        {
            "type": "trajectory",
            "trajectory_id": "traj-0001",
            "trajectory": {
                "agent": {"name": "claude-code", "model_name": "claude-sonnet"},
                "final_metrics": {"total_cost_usd": 0.02},
                "step_count": 2,
            },
        },
        {
            "type": "step",
            "trajectory_id": "traj-0001",
            "step": {
                "step_id": 1,
                "source": "user",
                "content": [
                    {"type": "text", "text": "Fix the failing test"},
                    {"type": "image", "source": {"media_type": "image/png", "path": "shot.png"}},
                ],
            },
        },
        {
            "type": "step",
            "trajectory_id": "traj-0001",
            "step": {
                "step_id": 2,
                "source": "agent",
                "stop_reason": "tools",
                "content": [
                    {"type": "reasoning", "text": "Run the suite first"},
                    {"type": "thinking", "thinking": "Check failures"},
                    {"type": "text", "text": "Running pytest"},
                    {"type": "action", "action_id": "act-1"},
                    {"type": "action", "action_id": "act-2"},
                ],
                "actions": [
                    {
                        "action_id": "act-1",
                        "type": "tool_call",
                        "name": "Bash",
                        "errored": True,
                        "arguments": {"command": "pytest"},
                        "output": [
                            {"type": "text", "text": "1 failed"},
                            {"type": "image", "source": {"media_type": "image/png", "path": "err.png"}},
                        ],
                    },
                    {
                        "action_id": "act-2",
                        "name": "Status",
                        "output": "clean",
                    },
                ],
            },
        },
    ]
    atif_v2.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    for target in (atif_v2, tmp_path):
        src = tp.read.atif(target)
        trajs = src.trajectories.collect()
        assert [(r.trajectory, r.agent, r.model, r.n_steps, r.final_metrics) for r in trajs] == [
            ("traj-0001", "claude-code", "claude-sonnet", 2, {"total_cost_usd": 0.02})
        ]
        steps = src.steps.collect()
        assert [(s.source, s.message, s.reasoning) for s in steps] == [
            ("user", f"Fix the failing test\n{IMAGE_PLACEHOLDER}", None),
            ("agent", "Running pytest", "Run the suite first\nCheck failures"),
        ]
        calls = src.tool_calls.collect()
        assert [(c.name, c.arguments, c.result) for c in calls] == [
            ("Bash", {"command": "pytest"}, f"1 failed\n{IMAGE_PLACEHOLDER}"),
            ("Status", None, "clean"),
        ]


def test_atif_v2_jsonl_interleaved_and_edge_cases(tmp_path):
    import json

    meta_only = tmp_path / "empty_meta.atif.jsonl"
    meta_only.write_text(
        json.dumps({"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}}) + "\n"
    )
    assert tp.read.atif(meta_only).trajectories.collect() == []

    stream = tmp_path / "interleaved.atif.jsonl"
    records = [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
        {
            "type": "trajectory",
            "trajectory_id": "traj-root",
            "trajectory": {"session_id": "shared-sess", "agent": {"name": "codex", "model_name": "gpt-5"}},
        },
        {
            "type": "trajectory",
            "trajectory_id": "traj-sub",
            "trajectory": {"session_id": "shared-sess", "agent": {"name": "codex", "model_name": "gpt-5-mini"}},
        },
        {
            "type": "trajectory",
            "trajectory_id": "traj-empty",
            "trajectory": {"agent": {"name": "codex"}},
        },
        {
            "type": "step",
            "trajectory_id": "traj-root",
            "step": {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "root-1"}]},
        },
        {
            "type": "step",
            "trajectory_id": "traj-sub",
            "step": {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "sub-1"}]},
        },
        {
            "type": "step",
            "trajectory_id": "traj-root",
            "step": {"step_id": 2, "source": "agent", "content": [{"type": "text", "text": "root-2"}]},
        },
        {
            "type": "step",
            "trajectory_id": "traj-headerless",
            "step": {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "orphan"}]},
        },
    ]
    stream.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    for target in (stream, tmp_path):
        src = tp.read.atif(target)
        trajs = src.trajectories.collect()
        assert [(r.trajectory, r.agent, r.model, r.n_steps) for r in trajs] == [
            ("traj-empty", "codex", None, 0),
            ("traj-headerless", None, None, 1),
            ("traj-root", "codex", "gpt-5", 2),
            ("traj-sub", "codex", "gpt-5-mini", 1),
        ]
        steps = src.steps.collect()
        assert [(s.trajectory, s.step, s.message) for s in steps] == [
            ("traj-headerless", 1, "orphan"),
            ("traj-root", 1, "root-1"),
            ("traj-root", 2, "root-2"),
            ("traj-sub", 1, "sub-1"),
        ]


def test_atif_v2_single_json_document(tmp_path):
    import json

    doc = {
        "schema_version": "ATIF-v2.0",
        "trajectory_id": "traj-json-1",
        "agent": {"name": "claude-code", "model_name": "claude-sonnet"},
        "steps": [
            {"step_id": 1, "source": "user", "content": [{"type": "text", "text": "Inspect repo"}]},
            {
                "step_id": 2,
                "source": "agent",
                "content": [
                    {"type": "reasoning", "text": "List files"},
                    {"type": "action", "action_id": "a1"},
                ],
                "actions": [{"action_id": "a1", "name": "List", "output": [{"type": "text", "text": "README.md"}]}],
            },
        ],
    }
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(doc))

    for target in (path, tmp_path):
        src = tp.read.atif(target)
        assert [(r.trajectory, r.agent, r.n_steps) for r in src.trajectories.collect()] == [
            ("traj-json-1", "claude-code", 2)
        ]
        steps = src.steps.collect()
        assert [(s.source, s.message, s.reasoning) for s in steps] == [
            ("user", "Inspect repo", None),
            ("agent", None, "List files"),
        ]
        calls = src.tool_calls.collect()
        assert [(c.name, c.arguments, c.result) for c in calls] == [("List", None, "README.md")]
