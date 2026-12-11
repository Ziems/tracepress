"""Live prompts: `tp.prompt(...)` as an LM step's instructions, changed while the pipeline runs."""

import asyncio
import itertools
import pickle

import pandas as pd
from fakes import FuncLM
from test_optimize import TRUTH, InstructionLM, Reflector
from test_server import STEPS, server, step, take  # noqa: F401  (server is a fixture)

import tracepress as tp
from tracepress.rows import Row

_names = itertools.count()


def fresh(text: str) -> tp.Prompt:
    """A prompt with a name no other test uses (prompts live for the whole process)."""
    return tp.prompt(f"test-{next(_names)}", text)


class ModeLM(FuncLM):
    """Answers with the mode its instructions name: B if they say MODE-B, else A."""

    def __init__(self, answer):
        super().__init__(lambda f: {})
        self.answer = answer

    def _answer(self, request):
        mode = "B" if "MODE-B" in str(request.system) else "A"
        self.fn = lambda fields: self.answer(fields, mode)
        return super()._answer(request)


class Paced(tp.adapters.base.RowsAdapter):
    """Rows one at a time, live, calling `between(i)` after row i has had time to be processed."""

    bounded = False

    def __init__(self, rows, schema, between):
        super().__init__(rows, schema)
        self.between = between

    async def events(self, table):
        for i, row in enumerate(self.rows, 1):
            yield tp.RowAdded(row)
            await asyncio.sleep(0.1)
            self.between(i)
        yield tp.Closed(self.rows[0].key[:1])


def three_steps(between):
    rows = [Row((("trial", "t"), ("step", i)), {"text": str(i)}) for i in (1, 2, 3)]
    return Paced(rows, tp.Schema(("trial", "step"), {"text": str}), between).table("rows")


def test_prompt_versions_and_text():
    p = fresh("first")
    assert (p.text, p.version, str(p)) == ("first", 1, "first")
    assert p.update("first").version == 1  # the same text isn't a change
    assert p.update("second").version == 2
    assert tp.prompt(p.name, "third").text == "third" and p.version == 3  # same name, same prompt


def test_unpickled_prompt_follows_this_process():
    p = fresh("here")
    copy = pickle.loads(pickle.dumps(p))
    p.update("changed")
    assert copy.text == "changed"  # an existing prompt isn't reset by an unpickled one


def test_fold_switches_prompt_mid_run_and_keeps_its_state():
    judge = fresh("Fold the steps. MODE-A")
    lm = ModeLM(lambda f, mode: {"trail": f"{f['previous_trail']}|{f['text']}{mode}"})
    switch = lambda i: i == 2 and judge.update("Fold the steps. MODE-B")
    fold = three_steps(switch).group_by("trial").lm_fold("trail, text -> trail", instructions=judge, lm=lm)
    (row,) = fold.collect()
    assert row.trail == "|1A|2A|3B"  # steps 1-2 under the old prompt, 3 under the new; the trail carried over
    assert lm.calls == 3  # nothing was redone


def test_map_switches_prompt_for_later_rows():
    label = fresh("Label it. MODE-A")
    lm = ModeLM(lambda f, mode: {"mode": mode})
    switch = lambda i: i == 1 and label.update("Label it. MODE-B")
    rows = three_steps(switch).lm_map("text -> mode", instructions=label, lm=lm).collect()
    assert [r.mode for r in rows] == ["A", "B", "B"] and lm.calls == 3


def test_reduce_uses_the_text_at_call_time(harbor_dir):
    summary = fresh("Summarize. MODE-A")
    table = (
        tp.read.harbor(harbor_dir)
        .steps.group_by("trial")
        .lm_reduce("message -> summary", instructions=summary, lm=ModeLM(lambda f, mode: {"summary": mode}))
    )
    summary.update("Summarize. MODE-B")  # after building, before running
    assert table.instructions == "Summarize. MODE-B"
    assert {r.summary for r in table.collect()} == {"B"}


def test_optimize_starts_from_the_prompts_current_text(harbor_dir):
    ask = fresh("Did the agent loop?")
    detector = (
        tp.read.harbor(harbor_dir)
        .steps.group_by("trial")
        .lm_reduce("trial, message -> doom_loop: bool", lm=InstructionLM(lambda f: {}), instructions=ask)
    )
    ask.update("Did the agent go around in circles?")
    labels = pd.DataFrame({"trial": list(TRUTH), "doom_loop": list(TRUTH.values())})
    tuned = detector.optimize(labels, metric="doom_loop", budget=20, reflection_lm=Reflector())
    assert tuned.optimize_report.before == "Did the agent go around in circles?"
    better = tuned.instructions
    assert better is not None
    ask.update(better)  # what you'd do on a live pipeline
    assert "GOOD" in (detector.instructions or "")


def test_server_pipeline_follows_update_prompt(server):  # noqa: F811
    client = tp.connect(server.address)
    client.declare({"steps": STEPS})
    label = fresh("Label it. MODE-A")
    lm = ModeLM(lambda f, mode: {"mode": mode})
    client.register(name="labels", pipeline=client.source.steps.lm_map("message -> mode", instructions=label, lm=lm))

    client.push([step("a", 1)], table="steps")
    (first,) = asyncio.run(take(client, "labels", 1, from_start=True))
    assert first.row.mode == "A"

    changed = client.update_prompt(label.name, "Label it. MODE-B")
    assert changed["version"] == 2
    assert {p["name"]: p["version"] for p in client.prompts()}[label.name] == 2

    async def second():
        task = asyncio.ensure_future(take(client, "labels", 1))
        await asyncio.sleep(0.5)
        await asyncio.get_running_loop().run_in_executor(None, lambda: client.push([step("a", 2)], table="steps"))
        return await task

    (row,) = asyncio.run(second())
    assert (row.row.step, row.row.mode) == (2, "B")  # the running pipeline switched; step 1 wasn't redone
