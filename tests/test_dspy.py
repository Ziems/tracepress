import asyncio
import json

import dspy
import pytest
from dspy.adapters.types.tool import ToolCallResults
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


def test_rlm_tool_shaped_input(tmp_path):
    inputs = {"actions": {"tool_calls": [{"name": "lookup", "args": {"n": 0}}]}}
    path = write_history(tmp_path / "rlm.json", execution("1/1", "pass", "", inputs=inputs))
    src = tp.read.dspy(path)
    (step,) = src.steps.collect()
    assert step.kind == "entry" and step.get("inputs") == inputs
    assert src.tool_calls.collect() == []


def test_ambiguous_tool_fields(tmp_path):
    calls = dspy.ToolCalls(tool_calls=[{"name": "lookup", "args": {"n": 0}}])
    path = write_history(tmp_path / "bad.json", {"actions": calls, "requests": calls})
    with pytest.raises(ValueError, match="message 1"):
        tp.read.dspy(path).steps.collect()


@pytest.fixture(scope="module")
def react_history():
    from dspy.utils import DummyLM

    def lookup(n: int):
        if n < 0:
            raise ValueError("negative index")
        return {"index": n}

    class Verify(dspy.Signature):
        question: str = dspy.InputField()
        count: int = dspy.OutputField()
        verified: bool = dspy.OutputField()

    program = dspy.ReAct(Verify, tools=[lookup], max_iters=1)
    answers = [
        {
            "next_thought": "Check both",
            "tool_calls": [
                {"name": "lookup", "args": {"n": -1}},
                {"name": "lookup", "args": {"n": 0}},
            ],
        },
        {"next_thought": "Partial", "tool_calls": [{"name": "submit", "args": {"count": 1, "verified": False}}]},
        {"next_thought": "None", "tool_calls": [{"name": "submit", "args": {"count": 0, "verified": True}}]},
    ]
    with dspy.context(lm=DummyLM(answers)):
        first = program(question="Both?")
        result = program(question="Negative?", history=first.history)
    return result.history.model_dump_json()


def test_native_react(tmp_path, react_history):
    path = tmp_path / "react.json"
    path.write_text(react_history, encoding="utf-8")
    src = tp.read.dspy(path)
    (history,) = src.histories.collect()
    assert history.values == {"n_steps": 3, "n_executions": 0, "outputs": {"count": 0, "verified": True}}
    steps = src.steps.collect()
    first, forced, continued = steps
    assert all(r.kind == "tools" and r.source == "agent" and r.observation is None for r in steps)
    for step, original in zip(steps, json.loads(react_history)["messages"], strict=True):
        del original["tool_calls"]
        assert step.fields == original
    assert first.reasoning == "Check both" and first.message is None and first.outputs == {}
    assert first.get("inputs") == {"question": "Both?"}
    assert forced.get("inputs") == {} and forced.turn_budget.startswith("No turns remain")
    assert forced.outputs == json.loads(forced.message) == {"count": 1, "verified": False}
    assert continued.get("inputs") == {"question": "Negative?"}
    assert continued.outputs == history.outputs == {"count": 0, "verified": True}
    assert type(history.outputs["count"]) is int and forced.outputs["verified"] is False

    calls = src.tool_calls.collect()
    failed, recovered, submit, last = calls
    assert failed.call_id == last.call_id
    assert failed.is_error is True and "negative index" in failed.result
    assert recovered.name == "lookup" and recovered.arguments == {"n": 0}
    assert recovered.result == {"index": 0} and recovered.is_error is False
    assert submit.name == last.name == "submit"
    assert submit.arguments == submit.result == forced.outputs
    assert last.result == continued.outputs
    assert [(r.step, r.call) for r in calls] == [(1, 0), (1, 1), (2, 0), (3, 0)]
    for row in calls:
        step = steps[row.step - 1]
        assert row.key == (*step.key, ("call", row.call)) and row.timestamp is None
        assert step.tool_calls[row.call] == {
            "id": row.call_id,
            "name": row.name,
            "arguments": row.arguments,
            "result": row.result,
            "is_error": row.is_error,
        }


def test_react_result_order_and_replay(tmp_path, histories, react_history):
    turn = json.loads(react_history)["messages"][0]
    del turn["turn_budget"]
    turn["tool_calls"]["tool_call_results"]["tool_call_results"].reverse()
    path = write_history(tmp_path / "react.json", turn)
    src = tp.read.dspy(tmp_path)
    assert sorted(r.n_executions for r in src.histories.collect()) == [0, 1, 3]
    assert tp.read.dspy(path).steps.collect()[0].turn_budget is None
    calls = src.tool_calls.collect()
    assert [r.is_error for r in calls] == [True, False]
    assert tp.replay(src, seed=2, shuffle_within=4, duplicates=0.5).tool_calls.collect() == calls


def test_request_only_predict_and_cot(tmp_path):
    from dspy.utils import DummyLM

    class Query(dspy.Signature):
        question: str = dspy.InputField()
        actions: dspy.ToolCalls = dspy.OutputField()

    answers = [
        {"actions": [{"name": "lookup", "args": {"n": 0}}]},
        {"plan": "Verify", "reasoning": "Verify", "actions": [{"name": "lookup", "args": {"n": 1}}]},
    ]
    with dspy.context(lm=DummyLM(answers), adapter=dspy.ChatAdapter()):
        predict = dspy.Predict(Query)(question="First?")
        cot = dspy.ChainOfThought(Query)(question="Again?")
    path = write_history(
        tmp_path / "tools.json",
        {"question": "First?", **predict.toDict()},
        {"question": "Again?", **cot.toDict()},
    )
    src = tp.read.dspy(path)
    (history,) = src.histories.collect()
    steps = src.steps.collect()
    assert history.outputs == {}
    assert [s.fields for s in steps] == [{"question": "First?"}, {"question": "Again?", "reasoning": "Verify"}]
    assert all(s.kind == "tools" and s.get("inputs") == {} and s.reasoning is None for s in steps)
    assert [(r.step, r.arguments, r.call_id, r.result, r.is_error) for r in src.tool_calls.collect()] == [
        (1, {"n": 0}, None, None, None),
        (2, {"n": 1}, None, None, None),
    ]

    async def closes():
        return [event async for event in src.events("tool_calls") if isinstance(event, Closed)]

    assert asyncio.run(closes()) == [Closed(step.key) for step in steps] + [Closed(history.key)]


def test_partial_results(tmp_path, react_history):
    first, _, submit = json.loads(react_history)["messages"]
    tools = first["tool_calls"]
    results = tools["tool_call_results"]["tool_call_results"]
    results.pop(0)
    results[0]["value"] = None
    pending = submit["tool_calls"]["tool_calls"][0]
    del pending["id"]
    turn = {"tool_calls": {"tool_calls": [pending]}}
    src = tp.read.dspy(write_history(tmp_path / "partial.json", turn, first))
    (history,) = src.histories.collect()
    assert history.outputs == {}
    start, end = src.steps.collect()
    assert start.kind == end.kind == "tools" and start.outputs == {}
    request, missing, success = src.tool_calls.collect()
    assert request.name == "submit" and request.call_id is None and request.is_error is None
    assert missing.result is None and missing.is_error is None
    assert success.result is None and success.is_error is False


@pytest.mark.parametrize("problem", ["no_id", "name", "duplicate", "unmatched", "duplicate_call", "mixed"])
def test_bad_react_turn(tmp_path, react_history, problem):
    first, _, submit = json.loads(react_history)["messages"]
    tools = first["tool_calls"]
    results = tools["tool_call_results"]["tool_call_results"]
    if problem == "no_id":
        del results[0]["call_id"]
    elif problem == "name":
        results[0]["name"] = "other"
    elif problem == "duplicate":
        results.append(results[0])
    elif problem == "unmatched":
        results[0]["call_id"] = "unknown"
    elif problem == "duplicate_call":
        tools["tool_calls"][1]["id"] = tools["tool_calls"][0]["id"]
    else:
        first = execution("1/1", "pass", "")
    path = write_history(tmp_path / "bad.json", submit, first)
    with pytest.raises(ValueError, match="message 2") as exc:
        tp.read.dspy(path).steps.collect()
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("problem", ["missing", "mismatch"])
def test_submit_needs_confirmed_outputs(tmp_path, react_history, problem):
    turn = json.loads(react_history)["messages"][-1]
    if problem == "missing":
        del turn["verified"]
    else:
        turn["count"] = False  # Distinct from the submitted integer 0.
    src = tp.read.dspy(write_history(tmp_path / "submit.json", turn))
    with pytest.raises(ValueError, match="message 1"):
        src.steps.collect()


@pytest.mark.parametrize("field", ["tool_calls", "actions"])
def test_standalone_submit_is_not_react(tmp_path, react_history, field):
    turn = json.loads(react_history)["messages"][-1]
    del turn["turn_budget"]
    turn[field] = turn.pop("tool_calls")
    src = tp.read.dspy(write_history(tmp_path / "standalone.json", turn))
    (step,) = src.steps.collect()
    assert step.get("inputs") == step.outputs == {}
    assert step.fields["count"] == 0 and step.fields["verified"] is True
    (call,) = src.tool_calls.collect()
    assert call.name == "submit" and call.result == {"count": 0, "verified": True}


def test_tool_call_lineage(tmp_path, react_history):
    path = tmp_path / "react.json"
    path.write_text(react_history, encoding="utf-8")
    counts = (
        tp.read.dspy(path)
        .tool_calls.group_by("step")
        .reduce(lambda rows: {"count": len(rows)}, columns={"count": int})
        .collect(lineage=True)
    )
    assert [r.count for r in counts] == [2, 1, 1]
    for row in counts:
        assert [c.key for c in row.inputs()] == [(*row.key, ("call", i)) for i in range(row.count)]


@pytest.mark.parametrize("turn", [{"question": "why?", "answer": 1}, {"tool_calls": [{"name": "lookup"}]}])
def test_no_generic_history_fallback(tmp_path, turn):
    path = write_history(tmp_path / "bad.json", turn)
    with pytest.raises(ValueError, match="message 1"):
        tp.read.dspy(path).steps.collect()


def test_empty_tool_calls_keeps_step(tmp_path):
    calls = dspy.ToolCalls(tool_calls=[])
    path = write_history(tmp_path / "empty.json", {"question": "Nothing to do?", "actions": calls})
    src = tp.read.dspy(path)
    (history,) = src.histories.collect()
    (step,) = src.steps.collect()
    assert history.values == {"n_steps": 1, "n_executions": 0, "outputs": {}}
    assert step.kind == "tools" and step.fields == {"question": "Nothing to do?"}
    assert step.tool_calls == src.tool_calls.collect() == []


def test_matches_idless_results_by_unique_name_in_request_order(tmp_path):
    calls = dspy.ToolCalls(
        tool_calls=[
            dspy.ToolCalls.ToolCall(name="lookup", args={"n": 0}),
            dspy.ToolCalls.ToolCall(id="known", name="lookup", args={"n": 1}),
            dspy.ToolCalls.ToolCall(name="check", args={}),
            dspy.ToolCalls.ToolCall(name="pending", args={}),
        ],
        tool_call_results=ToolCallResults(
            tool_call_results=[
                ToolCallResults.ToolCallResult(name="check", value="failed", is_error=True),
                ToolCallResults.ToolCallResult(call_id="known", name="lookup", value=1),
                ToolCallResults.ToolCallResult(name="lookup", value=None),
            ]
        ),
    )
    path = write_history(tmp_path / "idless.json", {"actions": calls})
    rows = tp.read.dspy(path).tool_calls.collect()
    assert [(r.name, r.call_id, r.result, r.is_error) for r in rows] == [
        ("lookup", None, None, False),
        ("lookup", "known", 1, False),
        ("check", None, "failed", True),
        ("pending", None, None, None),
    ]


@pytest.mark.parametrize("problem", ["ambiguous_request", "ambiguous_result", "wrong_name", "result_only_id"])
def test_rejects_bad_idless_pairing(tmp_path, problem):
    requests = [dspy.ToolCalls.ToolCall(name="lookup", args={"n": 0})]
    results = [ToolCallResults.ToolCallResult(name="lookup", value=None)]
    if problem == "ambiguous_request":
        requests.append(dspy.ToolCalls.ToolCall(name="lookup", args={"n": 1}))
    elif problem == "ambiguous_result":
        results.append(ToolCallResults.ToolCallResult(name="lookup", value=1))
    elif problem == "wrong_name":
        results[0].name = "Lookup"
    else:
        results[0].call_id = "known"
    calls = dspy.ToolCalls(tool_calls=requests, tool_call_results=ToolCallResults(tool_call_results=results))
    path = write_history(tmp_path / "bad.json", {"actions": calls})
    with pytest.raises(ValueError, match="message 1") as exc:
        tp.read.dspy(path).tool_calls.collect()
    assert str(path) in str(exc.value)


@pytest.mark.parametrize(
    ("field", "budget"),
    [("tool_calls", "Turn 1 of 1"), ("tool_calls", [1]), ("actions", "Turn 1 of 1 (this is your last turn).")],
)
def test_standalone_tool_metadata_stays_in_fields(tmp_path, field, budget):
    requests = [dspy.ToolCalls.ToolCall(name="submit", args={"value": 0})]
    calls = dspy.ToolCalls(
        tool_calls=requests,
        tool_call_results=ToolCallResults.from_tool_calls_and_values(requests, [{"value": 0}]),
    )
    fields = {"turn_budget": budget, "next_thought": {"user": "data"}, "value": 0}
    path = write_history(tmp_path / "standalone.json", {**fields, field: calls})
    src = tp.read.dspy(path)
    (step,) = src.steps.collect()
    assert step.fields == fields and step.get("inputs") == step.outputs == {}
    assert step.turn_budget is step.reasoning is step.message is None
    (call,) = src.tool_calls.collect()
    assert (call.name, call.result, call.is_error) == ("submit", {"value": 0}, False)


def test_native_react_submit_outputs_shadow_metadata(tmp_path):
    from dspy.utils import DummyLM

    class Collision(dspy.Signature):
        question: str = dspy.InputField()
        next_thought: bool = dspy.OutputField()
        turn_budget: int = dspy.OutputField()

    outputs = {"next_thought": False, "turn_budget": 5}
    answers = [
        {
            "next_thought": "This reasoning is replaced by the submitted output",
            "tool_calls": [
                {"name": "submit", "args": {"next_thought": True, "turn_budget": 5}},
                {"name": "submit", "args": outputs},
            ],
        }
    ]
    program = dspy.ReAct(Collision, tools=[], max_iters=1)
    with dspy.context(lm=DummyLM(answers)):
        result = program(question="What remains?")
    path = tmp_path / "collision.json"
    path.write_text(result.history.model_dump_json(), encoding="utf-8")
    src = tp.read.dspy(path)
    (step,) = src.steps.collect()
    (history,) = src.histories.collect()
    assert step.outputs == history.outputs == json.loads(step.message) == outputs
    assert step.get("inputs") == {"question": "What remains?"}
    assert step.fields == {"question": "What remains?", **outputs}
    assert step.turn_budget is step.reasoning is None

    turn = json.loads(result.history.model_dump_json())["messages"][0]
    turn["next_thought"] = True
    bad = write_history(tmp_path / "bad.json", turn)
    with pytest.raises(ValueError, match="message 1"):
        tp.read.dspy(bad).steps.collect()
