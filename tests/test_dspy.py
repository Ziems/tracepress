import asyncio
import json

import dspy
import pytest
from dspy.primitives.repl_types import EXTRACT_FALLBACK, REPLEntry, build_repl_event

import tracepress as tp
from tracepress.rows import Closed, RowAdded

VARIABLES = ["Variable: `values` (access it in your code)\nType: list"]
ERROR = "[Error] ZeroDivisionError: ['division by zero']"
DATA_URI = "data:image/png;base64,ZmFrZS1pbWFnZQ=="


def execution(iteration, code, output, *, inputs=None, outputs=None):
    return build_repl_event(
        {**(inputs or {}), "variables_info": VARIABLES, "iteration": iteration},
        REPLEntry(reasoning="Check the values", code=code, output=output),
        outputs,
    )


def write_history(path, *messages):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dspy.History(messages=list(messages)).model_dump_json(), encoding="utf-8")
    return path


@pytest.fixture
def histories(tmp_path):
    continued = write_history(
        tmp_path / "continued.json",
        execution(
            "1/2",
            "SUBMIT(count=0, verified=False)",
            "FINAL: {'count': 0, 'verified': False}",
            inputs={"values": [], "verify": False},
            outputs={"count": 0, "verified": False},
        ),
        execution("1/2", "1/0", ERROR, inputs={"values": [0, 2], "verify": False}),
        execution("2/2", "SUBMIT(count=2)", "FINAL: {'count': 2}", outputs={"count": 2}),
    )
    fallback = write_history(
        tmp_path / "nested" / "fallback.json",
        execution("1/1", "print(4)", "4\n", inputs={"values": [4]}),
        build_repl_event(None, EXTRACT_FALLBACK, {"count": 4, "preview": {"image": DATA_URI}}),
    )
    return continued, fallback


def test_continued_history(histories):
    src = tp.read.dspy(histories[0])
    (history,) = src.histories.collect()
    assert history.key == (("history", str(histories[0])),)
    assert history.values == {"n_steps": 3, "n_executions": 3, "outputs": {"count": 2}}

    first, error, last = src.steps.collect()
    assert [r.key for r in (first, error, last)] == [(*history.key, ("step", i)) for i in (1, 2, 3)]
    assert [r.iteration for r in (first, error, last)] == ["1/2", "1/2", "2/2"]
    assert all(r.source == "agent" and r.kind == "entry" for r in (first, error, last))
    assert first.variables_info == VARIABLES
    assert first.get("inputs") == {"values": [], "verify": False}
    assert first.get("inputs")["verify"] is False
    assert first.outputs == {"count": 0, "verified": False}
    assert type(first.outputs["count"]) is int and first.outputs["verified"] is False
    assert error.get("inputs") == {"values": [0, 2], "verify": False} and error.outputs == {}
    assert error.code == error.message == "1/0"
    assert error.observation == ERROR and error.reasoning == "Check the values"
    assert error.timestamp is None and error.model_name is None and not error.tool_calls
    assert last.get("inputs") == {} and last.outputs == {"count": 2}


def test_fallback(histories):
    src = tp.read.dspy(histories[1])
    (history,) = src.histories.collect()
    executed, fallback = src.steps.collect()
    assert (history.n_steps, history.n_executions) == (2, 1)
    assert executed.outputs == {} and executed.observation == "4\n"
    assert fallback.step == 2 and fallback.kind == "extract_fallback" and fallback.source == "agent"
    assert fallback.get("inputs") == {} and fallback.iteration is None and fallback.code is None
    assert fallback.reasoning is None and fallback.observation is None
    assert json.loads(fallback.message) == fallback.outputs == history.outputs
    assert fallback.outputs["count"] == 4
    assert "data:image/png;base64," not in fallback.message


def test_history_without_final_outputs(tmp_path):
    path = write_history(tmp_path / "error.json", execution("1/2", "1/0", ERROR))
    (history,) = tp.read.dspy(path).histories.collect()
    assert history.outputs == {}


def test_paths_and_closes(tmp_path, histories):
    async def events(source, table):
        return [event async for event in source.events(table)]

    for paths in (tmp_path, str(tmp_path / "**" / "*.json"), list(reversed(histories))):
        src = tp.read.dspy(paths)
        for table, counts in (("histories", (1, 1)), ("steps", (3, 2))):
            actual = []
            for event in asyncio.run(events(src, table)):
                if isinstance(event, RowAdded):
                    actual.append(event.row.key)
                else:
                    assert isinstance(event, Closed)
                    actual.append(event)
            expected = []
            for path, count in zip(histories, counts):
                prefix = (("history", str(path)),)
                if table == "histories":
                    expected.append(prefix)
                else:
                    expected.extend((*prefix, ("step", i)) for i in range(1, count + 1))
                expected.append(Closed(prefix))
            assert actual == expected


def test_grouped_steps_match_replay(histories):
    def collect(src):
        return (
            src.steps.group_by("history")
            .reduce(lambda rows: {"order": [(r.step, r.iteration) for r in rows]}, columns={"order": list})
            .collect()
        )

    src = tp.read.dspy(histories)
    batch = collect(src)
    assert [r.order for r in batch] == [[(1, "1/2"), (2, "1/2"), (3, "2/2")], [(1, "1/1"), (2, None)]]
    for seed in range(3):
        assert collect(tp.replay(src, seed=seed, shuffle_within=4, duplicates=0.3)) == batch


def test_join_reads_each_history_once(histories, monkeypatch):
    from tracepress.sources import dspy as source

    reads = []
    load = source._load_steps

    def counting(path):
        reads.append(path)
        return load(path)

    monkeypatch.setattr(source, "_load_steps", counting)
    src = tp.read.dspy(histories)
    joined = src.steps.join(src.histories, on="history", columns=["n_steps"])
    assert not reads
    rows = joined.collect()
    assert [r.n_steps for r in rows] == [3, 3, 3, 2, 2]
    assert reads == list(histories)


def test_history_lineage(histories):
    counts = (
        tp.read.dspy(histories)
        .steps.group_by("history")
        .reduce(lambda rows: {"count": len(rows)}, columns={"count": int})
        .collect(lineage=True)
    )
    assert [r.count for r in counts] == [3, 2]
    for row in counts:
        assert [s.key for s in row.inputs()] == [(*row.key, ("step", i)) for i in range(1, row.count + 1)]


@pytest.mark.asyncio
async def test_history_loading_is_lazy(histories):
    first, second = histories
    second.write_text("{", encoding="utf-8")
    src = tp.read.dspy(histories)
    assert src.histories.schema.levels == ("history",)
    events = aiter(src.events("histories"))
    row = await anext(events)
    assert isinstance(row, RowAdded) and row.row.history == str(first)
    assert await anext(events) == Closed(row.row.key)
    with pytest.raises(ValueError, match="invalid DSPy history JSON"):
        await anext(events)


@pytest.mark.asyncio
async def test_duplicate_paths_do_not_repeat_rows(histories):
    first, second = histories
    src = tp.read.dspy([first, second, first])
    assert [event.row.history async for event in src.events("histories") if isinstance(event, RowAdded)] == [
        str(first),
        str(second),
    ]


@pytest.mark.parametrize("metadata", [{"iteration": 1}, {"variables_info": "not a list"}])
def test_invalid_metadata(tmp_path, metadata):
    event = execution("1/1", "pass", "")
    event.update(metadata)
    path = write_history(tmp_path / "bad.json", event)
    with pytest.raises(ValueError, match="message 1"):
        tp.read.dspy(path).steps.collect()


@pytest.mark.parametrize("message", [{"repl_entry": {}}, {"repl_entry": {"__dspy_repl__": "entry"}}])
def test_invalid_event_has_path_and_index(tmp_path, message):
    path = write_history(tmp_path / "bad.json", execution("1/2", "print(1)", "1\n"), message)
    src = tp.read.dspy(path)
    with pytest.raises(ValueError, match=r"message 2\b") as exc:
        src.steps.collect()
    assert str(path) in str(exc.value)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("payload", ['{"messages": []}', '{"trajectory": []}', "{"])
def test_invalid_history_has_path(tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_text(payload, encoding="utf-8")
    src = tp.read.dspy(path)
    with pytest.raises(ValueError) as exc:
        src.histories.collect()
    assert str(path) in str(exc.value)


def test_no_history_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        tp.read.dspy(tmp_path / "missing.json")


def test_reordered_metadata_is_rejected(tmp_path):
    path = tmp_path / "sorted.json"
    event = execution("1/1", "print(1)", "1", outputs={"answer": 1})
    data = dspy.History(messages=[event]).model_dump(mode="json")
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="message 1") as exc:
        tp.read.dspy(path).steps.collect()
    assert "key order" in str(exc.value.__cause__)


def test_missing_file_in_list(histories):
    with pytest.raises(FileNotFoundError):
        tp.read.dspy([histories[0], histories[0].with_name("missing.json")])


def test_native_image_preserves_other_inputs(tmp_path):
    inputs = {"photos": [dspy.Image(DATA_URI)], "values": [0, 2]}
    path = write_history(tmp_path / "image.json", execution("1/1", "pass", "", inputs=inputs))
    (step,) = tp.read.dspy(path).steps.collect()
    assert step.get("inputs") == {"photos": ["[image omitted]"], "values": [0, 2]}
