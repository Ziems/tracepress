---
name: tracepress-analyze-traces
description: Analyze agent traces (Harbor jobs, ATIF trajectories) with TracePress, LLM-powered map/reduce in Python. Use when asked to find failure modes, summarize or compare agent runs, explain why trials failed, or dig into steps, trials, tasks or benchmarks of agent traces.
---

# Analyzing agent traces with TracePress

TracePress runs DSPy-style LLM operators over tables of trace data. Pipelines are lazy:
build them with table methods, then run them with `collect()`. Every LLM call goes through
DSPy's disk cache, so rerunning a pipeline only pays for prompts that changed.

## When to use

- "Why did these trials fail?", "What are the common failure modes?"
- Comparing attempts, agents or models on the same tasks
- Summarizing what an agent did, step by step or per trial
- Drilling from an aggregate finding back to the exact steps behind it
- Auditing the agent's reasoning (chain of thought) against what it actually did

For live or streamed traces, use the `tracepress-stream-traces` skill instead.

## Setup

- In the TracePress repo: `uv sync`; run code with `uv run python ...`.
- Anywhere else, check it's installed with `python -c "import tracepress"`. If that fails, install it
  from PyPI: `uv add tracepress` in a uv project, otherwise `pip install tracepress`.
- If something in this skill isn't supported, check you're on the latest version
  (`python -c "from importlib.metadata import version; print(version('tracepress'))"`) and upgrade:
  `uv add -U tracepress` or `pip install -U tracepress`.
- **There is no default model.** Configure one before running anything:
  `tp.configure(lm="openrouter:openai/gpt-6-luna")`. That's the suggested model, at about $0.10
  per million input tokens and $0.50 per million output tokens. Without one, a run fails with
  "No LM configured". Use the model the user names if they name one.
- Model strings are `provider:model`:
  - `openrouter:<model>` needs `OPENROUTER_API_KEY`.
  - `portkey:<provider slug>/<model>` (Portkey Model Catalog) needs `PORTKEY_API_KEY`.
  - `typesafe:jev-latest` (TypeSafe's Jev) needs `TYPESAFE_API_KEY`.
  - A plain DSPy model string, with no `provider:` prefix, also works.
- **Decision stages can use typed outputs.** When a stage's job is to classify, flag, pick or
  score (did this step fail? which agent? which error mode? how severe?), give it decision
  outputs instead of free text: `Noul` (yes/no), `Annotated[Literal[...], Choice]` (one of fixed
  options) or `Score`, all from `dspy.experimental`. Use a class signature, and give every
  decision output a `desc` stating the question. These run on any configured model, and the
  labels are easier to count and filter than prose.
  - Don't add a free-text `reason` to a classification stage just to justify the label. Add one
    only if the user wants explanations.
  - Stages can use different models, set per operator with `lm=`: e.g. a generative `lm_map`
    that writes notes, then a decision stage on another model. Use the model the user configured
    unless they ask for a different one per stage.
  - Classification-only models such as `typesafe:jev-latest` can run a stage only if every output
    is a decision output (no `str`). Use one only if the user asks for it and its key is already
    set.

  ```python
  from typing import Annotated, Literal
  import dspy
  from dspy.experimental import Choice, Noul


  class Triage(dspy.Signature):
      """Judge one step of an agent's trace."""

      message: str = dspy.InputField()
      failed: Noul = dspy.OutputField(desc="Did this step fail?")
      kind: Annotated[Literal["tool", "reasoning", "planning"], Choice] = dspy.OutputField(
          desc="What kind of mistake it is, if any"
      )


  judged = steps.lm_map(Triage)
  ```

  Keys are loaded from `.env` in the working directory. Override the model per operator with
  `lm=`.

## Steps

1. **Load the traces and look before spending.** Loading and plain Python operators cost nothing.

   ```python
   import tracepress as tp

   tp.configure(lm="openrouter:openai/gpt-6-luna")  # required; suggested model, or the user's choice
   src = tp.read.harbor("path/to/job_or_trials_dir")  # or tasks=[...], limit=N
   trials = src.table("trials").to_pandas()
   trials.groupby("task").reward.mean().sort_values()
   ```

   Harbor tables (hierarchy `dataset > task > trial > step`):
   - `trials`: `job_id, agent, model, agent_kwargs, reward, exception_type, exception_message,
     cost_usd, input_tokens, output_tokens, cache_tokens, started_at, finished_at, duration_s, path`
   - `steps`: `source` ("user"/"agent"), `message, reasoning, tool_calls` (list of
     `{id, name, arguments, result}`), `observation, model_name, timestamp, metrics, is_sidechain`,
     plus `job_id, agent, model`
   - `tool_calls`: one row per call (`name, arguments, result`)
   - `tests`: per-test `name, status, message, trace` from the verifier

   `tp.read.atif(path)` reads ATIF trajectories (`trajectories`, `steps`, `tool_calls`): a `.json`
   file per trajectory, a `.jsonl` bundle with one per line, a directory of either, or a glob.
   Images in tool results are replaced with `[image omitted]`.

   Other sources, all with `steps` and `tool_calls` tables in the same step columns (so
   the same signatures work), plus `is_error` on each call:
   - `tp.read.claude_code(path=None, project=None, limit=None)` and `tp.read.codex(...)`: the
     user's own coding-agent sessions (`~/.claude/projects`, `~/.codex/sessions`). Hierarchy
     `project > session > step`; a `sessions` table has `prompt, cwd, git_branch, model`, timing,
     tokens and `n_tool_errors` (Claude Code adds `title`, `n_subagents`). Subagent steps have
     `is_sidechain=True` and an `agent_id`. Harness-injected messages are `source="system"`.
     These are private: don't copy their contents into files the user didn't ask for.
   - `tp.read.otel(path)`: OTLP JSON span files. Hierarchy `trace > step` (and `trace > span`).
     Tables `traces` (status, error, tokens, input/output), `spans` (the raw tree:
     `parent_span_id, depth, span_type, attributes`), `steps` (with `agent_name, service_name`)
     and `tool_calls`. There is no reward; use `traces.status` / `error` as the outcome.

2. **Estimate the cost.** There's roughly one call per row for `lm_map` / `lm_filter` / `lm_extract`
   and one per group for `lm_reduce`. A step-level map dominates: count steps first with
   `len(src.table("steps").collect())`. As a reference,
   six Harbor tasks (30 trials, about 530 agent steps) through a four-level pipeline was 546 calls,
   about $0.08 and 1–2 minutes uncached. Tell the user the estimate before running anything large.

3. **Build the pipeline.** Signatures are one-line DSPy strings. Inputs bind to columns by name,
   and outputs become new columns. An untyped input takes its column's type (`reward` is a float),
   so annotate only outputs that aren't text (`is_mistake: bool`, `items: list[str]`).

   ```python
   import dspy

   failed_tests = (
       src.tests.filter(lambda r: r.status != "passed")
       .group_by("trial")
       .reduce(lambda rs: {"failed_tests": ", ".join(r.name.split("::")[-1] for r in rs)}, columns={"failed_tests": str})
   )

   notes = src.steps.lm_map(
       "step -> what_happened, is_mistake: bool",
       instructions="Summarize this step in one sentence; was it a mistake? "
       "For a user step (the first is the task), say what the agent was asked to do.",
   )
   per_trial = (
       notes.join(src.trials, on="trial")
       .join(failed_tests, on="trial")
       .group_by("trial")
       .lm_reduce(
           "instruction, reward, failed_tests, what_happened, is_mistake -> summary, failure_mode",
           instructions="... explain the failure using the verifier's failed tests.",
       )
   )
   per_task = per_trial.group_by("task").lm_reduce(
       "task, summary, failure_mode, reward -> common_failures: list[str], what_passing_runs_did_differently",
       instructions="Write each failure as what the agent was supposed to do and what it did instead.",
       module=dspy.ChainOfThought,
   )
   ```

   Before writing it, read "Getting good output" below: which operators get Chain of Thought,
   and what context to pass in.

   **Name the row's own level to pass the whole row**: `step` on a steps table is the step's
   `source, message, reasoning, tool_calls, observation` as one record (the same in `lm_reduce` and
   `lm_fold`, where `step` gives each child step). Otherwise pass columns as they are (e.g.
   `name, arguments: dict, result` for a `tool_calls` row) rather than rendering them into one text
   column: DSPy labels each field, and nothing gets cut. Don't clip tool output in prompts; an error is often in the middle of a long
   log. (`clip` in `tracepress.pipelines.harbor` is for printing results.) `examples/failure_modes.py` has the full four-level
   pipeline, including failed-run counts.

   Operators:
   - `map(fn, columns=...)`, `filter(pred)`, `select(*cols)`, `explode(col)`: plain Python, free
   - `join(other, on=...)`: adds the columns of `other`'s matching row. `on` is required: a key
     level (other's levels must be a prefix of this table's, e.g.
     `src.steps.join(src.trials, on="trial")`), or columns both tables have, for a lookup table
     with one row per value (this waits for the whole lookup table). `how="inner"` drops rows
     with no match, `columns=[...]` adds only some columns, and `suffix="_x"` keeps both copies
     of a column both tables have (otherwise that's an error)
   - `lm_map(sig)`: one call per row; outputs added as columns
   - `lm_filter(sig)`: keeps rows where the signature's single `bool` output is true
   - `lm_extract("x -> items: list[str]", keep=(...))`: one new row per list element, one level deeper
   - `group_by(*names).lm_reduce(sig)`: one row per group; `group_by()` reduces the whole table
   - `group_by(*names).reduce(fn, columns={...})`: Python reduce, `fn(rows) -> dict`. `columns`
     (name -> type of what `fn` returns) is required. It's how a later `join` + `lm_reduce` knows
     the column holds one value per group. A group `fn` never saw (a trial with no failed tests)
     gets `None` after a left join
   - `rerun(edit={("trial", "t1"): {"reward": 1.0}})` or `{("trial", "t1"): ("trial", "t2")}`: the
     table as if those rows had been different; only work above the edit makes new LM calls
   - `collect(lineage=True)` then `row.inputs()`: the rows a result was built from, down to steps
   - `step.optimize(labels, metric="col")`: tune an LM step's instructions with GEPA against labeled
     rows (a DataFrame with the step's key column and the answer); `.optimize_report` shows the gain
   - `tracepress serve` + `tp.connect(addr)`: keep pipelines running on a live stream. Build them on
     `client.source`, then `client.register(name=..., pipeline=...)`; any client can
     `client.listen(name)`

   How `lm_reduce` binds its inputs:
   - An input naming a **group key** (a hierarchy level, or an extra column passed to `group_by`)
     gets that single value.
   - An input naming a column that is **constant within the group** (a trial's `reward` or
     `instruction` on its steps, joined from `src.trials`) also gets a single value, and the
     column is carried onto the output rows so the next level up can use it.
   - Any other input names a **child column**. The children arrive as one record per child, so
     values from the same child stay together.
   - `rows` gets whole child records.
   - Grouping by a level also groups by its ancestors. `group_by("task", "agent")` compares agents
     within each task.
   - Large groups are split into chunks and merged automatically (`reduce_chunk_chars`).

4. **Try it on a sliver first.** Run with `tp.read.harbor(path, limit=1)` (or one task), read the
   outputs, and tune the instructions. Then run the full set; unchanged prompts come from the cache.

   If the user has labels for some rows (a CSV of trials marked doom loop or not, say), let GEPA
   tune the step's instructions against them instead of guessing. Call it on the LM step itself:

   ```python
   detector = src.steps.group_by("trial").lm_reduce("source, message, tool_calls -> doom_loop: bool")
   tuned = detector.optimize(labels, metric="doom_loop")  # labels: DataFrame with trial, doom_loop
   print(tuned.optimize_report)  # held-out score before and after
   tuned.instructions  # show the user the tuned prompt
   ```

   Only that step reruns per candidate prompt, so it's cheap, but it needs enough labels to hold
   some out: with a dozen, the held-out score is noise. Show the user the report and the new
   instructions before using the tuned step. `examples/optimize_step_kinds.py` is a full example.

5. **Run and check the stats.**

   ```python
   notes_rows, trial_rows, task_rows = tp.collect(notes, per_trial, per_task)  # shared work runs once
   tp.last_run()  # calls, errors, fallbacks, timeouts, tokens, seconds; .latency() for percentiles
   tp.last_run().status  # "completed", "failed" or "cancelled"; .error says why
   ```

   A run with skipped rows is still `completed`, so check `errors` as well as `status`.

   `collect()` returns a `list[Row]`, not a DataFrame: use `tp.rows_to_pandas(rows)` (key levels
   become columns), or `table.to_pandas()` to run and convert in one go. Read a row's fields as
   attributes (`row.summary`) or with `row.to_dict()`.

   In Jupyter (or any running event loop), use `await tp.acollect(...)` / `await table.acollect()`.
   LM errors are skipped by default and counted in `errors`. Pass `on_error="raise"` to fail fast.

   To put results in Grafana, Langfuse or another OpenTelemetry backend, use a sink rather than
   writing an export loop: `table.to(tp.sinks.otlp(endpoint, label="col", explanation="col"))`.
   Rows from OTel traces join the agent's own trace. See `docs/cookbooks/export.mdx`.

6. **Dig into the results.** Every row keeps its full key, so you can trace any summary back to its
   steps.

   ```python
   df = tp.rows_to_pandas(notes_rows)  # key levels become columns
   df[(df.trial == "some-trial") & df.is_mistake]  # the steps behind a trial's failure
   ```

   To see exactly what a conclusion was built from, collect with lineage and walk down. Each
   `inputs()` returns the rows one level below: a task's runs, a run's steps.

   ```python
   top = overall.collect(lineage=True)[0]
   for task in top.inputs():
       print(task.task, task.common_failures)
   task.inputs()[0].inputs()  # a run's steps
   ```

   To test a hypothesis ("would this cause go away if run t1 had passed?"), rerun with an edit.
   Only the reduces above the edited rows make new LM calls; check `tp.last_run()`:

   ```python
   what_if = overall.rerun(edit={("trial", "t1"): ("trial", "t2")})  # t1 as if it had gone like t2
   what_if = overall.rerun(edit={("trial", "t1"): {"reward": 1.0}})  # or just change columns
   ```

   To ask a new question without redoing the step-level work, feed results back in:
   `tp.from_rows(trial_rows).lm_map("summary, failure_mode -> category").collect()`.
   `examples/explore_results.ipynb` walks through all of this.

## Getting good output

Two habits make the biggest difference to what the user reads.

**1. Use Chain of Thought on the bottleneck operators.** Pass `module=dspy.ChainOfThought` to the
operators that run few calls but decide what the user sees or what survives downstream:
- final reduces (per task, per benchmark), whose output is the answer
- judges and classifiers whose labels get counted or acted on
- `lm_filter` gates that drop rows everything later depends on

Don't use it on wide per-row maps, such as one call per step over thousands of steps. There it
multiplies cost and time, and a single row's summary rarely needs the reasoning. If unsure, use it
where there's at most one call per trial or per group.

**2. Give the LM the context a reader needs.** Look at what the tables hold before building, then
pass in everything that explains the run. Summaries are only as specific as their inputs.
- **The goal:** keep the task or user prompt (the user step in Harbor and ATIF), so summaries can
  say what the agent was meant to do.
- **The outcome:** reward, pass or fail, exception type and message.
- **Ground truth:** failed tests and their messages (Harbor's `tests` table), or any verifier or
  grader output. Agents often claim success; without ground truth the failures come out vague.
- **Comparison keys:** model, agent or config, when the question compares them.
- **The agent's reasoning:** when steps have a `reasoning` column (chain of thought), use it.
  Include it in the signature. It's often the clearest signal of why a run
  went wrong. Check whether `reasoning` is non-empty before relying on it: some agents (e.g. Claude
  Code in Harbor) record redacted or empty reasoning.
- **Counts and rates:** compute them in Python (a `reduce`) and `join` them on. LMs miscount.

Attach trial-level facts to child rows with `join`; they become scalar reduce inputs on their own. Then phrase the output for a reader who hasn't seen the traces.
For failures, that means "supposed to X, but did Y", ending with how many runs it affected.
`examples/failure_modes.py` does all of this.

**Auditing reasoning.** To check whether an agent did what it thought, give each step with
reasoning one `lm_map` with `task, reasoning, action -> matches_action: bool, red_flag, note`. Make
`red_flag` a `Literal` (gave up, rationalized a failure, gaming the tests, skipped verification,
ignored evidence, or none), and ask the note to quote the reasoning. Then run a Chain of Thought
`lm_reduce` per run that receives `step_id`, so it can cite real step numbers. Keep the flag list
short and sharp: a vague flag like "unjustified assumption" fires on everything and buries the
signal. Section 7 of `examples/explore_results.ipynb` is a worked example.

## Built-in pipelines

For Harbor jobs, `tp.pipelines.harbor` has the two failure taxonomies from the Terminal-Bench 2.0
paper (arXiv:2601.11868). Try these before writing your own failure analysis when the user asks
"how do these runs fail?" in Terminal-Bench terms.

```python
from tracepress.pipelines import harbor

modes = harbor.trajectory_taxonomy(src)  # one row per (failed trial, failure mode)
wide = harbor.trajectory_labels_wide(modes.collect())  # one dict per trial, plus class rollups
commands = harbor.step_taxonomy(src)  # one row per failed tool call
```

- `trajectory_taxonomy(src, failed_only=True, modes=TRAJECTORY_MODES)`: each agent step is
  digested, the digests are joined into a per-trial transcript, and each of the 9 modes gets its
  own rubric judge. Columns: `failure_mode`, `mode_class`, `matched`, `rationale` (cites step
  numbers) and `transcript`. Cost: one call per agent step plus 9 per trial.
- `step_taxonomy(src, failed_only=False, taxonomy=COMMAND_TAXONOMY)`: detects whether each tool
  call failed, then classifies it as `error_category` / `error_subcategory`. A subcategory outside
  the taxonomy becomes `"other"`. Cost: one call per tool call plus one per failure.
- Both taxonomies are plain dicts (`TRAJECTORY_MODES` of `Mode(cls, name, definition, rubric)`,
  `COMMAND_TAXONOMY` of category to subcategories). Copy and edit them to change the labels.
- `examples/harbor_taxonomy.py` runs both and prints rates. Section 6 of the notebook shows
  them as tables.

## Pitfalls

- **Pass plain Python values into pipelines, not numpy or pandas values.** `np.float64(1.0)` renders
  differently in prompts than `1.0`, which changes the prompt and misses the cache. Build lookups
  from `Row`s, not DataFrame columns.
- **Don't name a column after a key level.** For example, use `step_text`, not `step`. `map` raises
  an error when a column would shadow a level, and a signature input named `step` on a steps table
  means the whole step.
- **`lm_filter` needs exactly one `bool` output**, and `lm_extract` exactly one `list[...]` output.
  Unknown input names fail when the pipeline is built, before any LLM call.
- **Changing prompts, instructions or input rendering re-runs those calls.** Avoid gratuitous edits
  once results are cached.
- **`emit="update"` only matters for live streams.** In batch mode it changes nothing.
- **Timeouts:** calls time out after `request_timeout` (30s) or `reduce_timeout` (120s) and are retried
  up to `timeout_retries` (2) times. Adjust with `tp.configure(...)`; this doesn't affect the cache.
