# TracePress spec (working draft)

Living record of decisions from design discussions. Open questions are marked **OPEN**.

## Goal

Semantic (LLM-powered) map/reduce over agent traces, in Python, built on DSPy.
Both static datasets and live streams, with almost identical pipeline code.

## Core model

- **Tables are immutable.** Every operation returns a new table (Spark DataFrame style).
- **Rows carry a hierarchical key**, e.g. `benchmark > task > trial > step`. Derived rows
  inherit their parent's key, which gives lineage / drill-down for free.
- **Signatures are one-line DSPy strings**: `"source, message, tool_calls -> what_happened, is_mistake: bool"`.
  A full `dspy.Signature` class is also accepted for complex cases.
  Inputs bind to columns by name; outputs become new columns.
- **Operators are prefixed `lm_`** when they call an LLM.
- **Lazy plans.** `.collect()` runs a plan in batch, `.start(sink=...)` runs it as a stream.

## Batch = finished stream

Sources emit events:

- `row_added` – a step / trace arrived
- `group_closed` – a trace finished, or all children of a group finished
- `row_updated` – a provisional result changed (only with `emit="update"`)

A static source emits every row, then every close. The engine can't tell the difference.

## v1 operators

| Operator | Rows in → out | Notes |
|---|---|---|
| `map`, `filter` | 1 → 1 / 0–1 | Plain Python, no LLM; cheap pre-filtering |
| `lm_map` | 1 → 1 | Adds output columns |
| `lm_filter` | 1 → 0–1 | Signature with a single bool output |
| `.steps()`, `explode` | 1 → N | Finer grain |
| `lm_extract` | 1 → N | Produces new entities (e.g. failures); rows inherit parent key |
| `group_by(...).lm_reduce(...)` | N → 1 | Coarser grain; output has group keys + reduce outputs |
| `group_by(...).lm_fold(...)` | N → 1 (running) | Carries state through each group's children in key order |

`group_by` accepts any field (e.g. `agent`, `model`), not just hierarchy levels.

### Folds

```python
steps.group_by("trial").lm_fold("progress, step_text -> progress, stuck: bool", emit="update")
```

- Fields on both sides of the arrow are **state**. The LM sees them as `previous_<name>`,
  because DSPy forbids the same name as both input and output. Other inputs bind to the
  newest child's columns or to group keys.
- `init={...}` sets initial state (default `""`, `[]`, `0` or `False` by type).
- One LM call per child, sequential within a group; groups run concurrently.
- The output row is the state after the last child.
- **Out-of-order children rewind.** Each group keeps its children sorted by key plus the
  state after each child. A child that lands before already-processed ones recomputes
  from its position, so the final state never depends on arrival order.

### Reduce emission

`emit="close"` is the default: one final result per group.
`emit="update"` / `emit=tp.every(n)` also emits provisional rows (`final=False`) on live
streams. Both `lm_reduce` and `lm_fold` accept it.

- In batch mode the flag is a no-op (everything is already closed), and costs nothing.
- For `lm_reduce`, provisional results come from a derived "running" signature
  (`current, new_<children> -> outputs`) fed each batch of n new children. **The final row
  always comes from a full reduce at close**, so it equals the batch result exactly.
- For `lm_fold`, provisional rows are the state so far; `every(n)` only thins out emission.
- Versions increase with each emitted row for a key, and the final row has the highest. Every
  consumer keeps the newest version, so a slow provisional update can't overwrite a final row.
- Time-based `tp.every("30s")` is not built yet.
- `table.events()` streams every output event (provisional rows and closes included);
  `collect()` returns only final rows.

### Reduce input binding

Same by-name binding as `lm_map`, with one change inside a reduce:

- An input naming a **child column** receives a **list** of that column's values.
- An input naming a **group key** receives the **scalar** key value.
- A reserved name (e.g. `rows`) receives whole child records.
- A name that is part of the group key always binds to the key (it is constant within the
  group). This lets `group_by("trial", "reward")` pass `reward` as a scalar.
- A column the schema knows is constant within the group (its `grain` is at or above the
  group's depth: Harbor's `model` on steps, or anything joined from `trials`) also binds as a
  scalar, and is carried onto the output rows.

```python
per_trial.group_by("task").lm_reduce(
    "task, summary, failure_mode, succeeded -> common_failures: list[str], success_rate_notes"
)
# task: str (key); summary / failure_mode / succeeded: one entry per trial
```

List inputs stay aligned per child: the LLM sees one row per child, not separate lists,
so it can tell which summary goes with which outcome.

Internally, each reduce follows Spark's `Aggregator` shape. The engine derives these from
the one reduce signature; users can override them with `merge="..."` / `fold="..."`:

| Spark | TracePress use |
|---|---|
| `reduce(buf, row)` | **fold**: incremental update for `emit="update"` |
| `merge(b1, b2)` | **merge**: combines partial outputs when tree-reducing large groups |
| `finish(buf)` | final pass on group close |

Groups that don't fit in context are chunked under a hard size budget, and the chunk
results are combined with the merge signature.

### Deferred

- **Semantic joins** (`lm_join` predicate). Key joins exist, and always name their key with
  `on`. `steps.join(trials, on="trial")` matches on key levels (the other table's levels must be
  a prefix of this one's) and streams. `trials.join(task_info, on="task_name")` matches on
  columns, needs one right row per value, and waits for the right side to end. Both are
  many-to-one, `how="left"` (default) or `"inner"`; `columns=` picks the columns to add, and a
  column on both tables is an error unless `suffix=` renames the right copy (in a level join,
  columns the left already holds once per matched key are skipped). Right, outer and
  many-to-many joins are not supported: they'd make rows whose key isn't the left row's.

### Lineage and what-if reruns

- `collect(lineage=True)` (also `tp.collect`, `acollect`) records what each row was built
  from. `row.inputs()` returns a reduce row's children; row-by-row operators (maps, joins,
  filters) pass their input's lineage through, so a per-task row's inputs are its trace
  summaries and theirs are steps. Source rows have no inputs; joins follow their left side.
  It's off by default because it keeps every intermediate row alive.
- `table.rerun(edit={key: values_or_other_key})` returns the table as if some rows had been
  different. A key is a `(level, id)` pair or a full key. Each edit is inserted (an `EditOp`)
  right after the nearest node at or above the table whose rows are keyed down to that level,
  and the plan above it is copied; untouched parts are shared. An edit to another row's key
  copies that row's values, read by running the plan up to that node once. An edit that
  matches no row fails the run. Unchanged LM calls hit DSPy's cache, so only dependent work
  pays.

### Tuning a step's prompt

- Every LM node records an `LMSpec` (`Node.spec`): its op, current instructions, outputs, and a
  `remake(input_table, instructions)` that re-calls the same method. `table.instructions` reads it.
- `table.optimize(labels, metric, optimizer="gepa", budget=60, val_frac=0.3, seed=0,
  reflection_lm=None)` tunes the table's own LM step. Labels carry the table's key column(s)
  (at least its deepest level) plus the answer. `metric` is an output column matched exactly
  (strings case-insensitively), or `fn(row, label) -> score | (score, feedback)`.
- The step's input rows are collected once. Each candidate runs only the rebuilt step over the
  labeled examples GEPA picks, through a `RowsSource` that keeps the input table's schema (so
  group constants bind as before). GEPA reflects on inputs, outputs and
  feedback such as "Expected doom_loop=True, got False". The result is the same step with the best
  instructions, plus `.optimize_report` (train and held-out scores before and after, candidates,
  LM calls and cost of running the step; reflection calls aren't counted). GEPA's progress goes
  to the `tracepress` logger at debug level.

### Server (`tracepress serve`, `tp.connect`)

- One process holds a `Hub`: per table, the events pushed so far (`--retain` caps them) and
  subscribers. A `ServerSource` (live, unbounded) reads it: history first, then new events.
- Clients declare tables (JSON `Schema`s; `client.stream(source)` does it), push events as
  JSON (`client.push`, or `client.stream` from any source in a background thread), and build
  pipelines on `client.source`, a `RemoteSource` with the server's tables and no rows (collecting
  it locally raises).
- `client.register(name=, pipeline=)` cloudpickles the plan's `Node` graph. The server swaps
  every `RemoteSource` source node for its `ServerSource` and runs the plan with
  `runtime.stream_events` as a background task; re-registering a name replaces it. Rows and
  closes go to listeners as JSON over a websocket (`client.listen(name, from_start=False)`
  yields `RowAdded | RowUpdated | Closed`, matching `table.events()`); `from_start` sends the newest version of each row so
  far first. Unregistering, or the pipeline stopping, ends listeners' streams; a client hanging
  up ends its own listener at once, even while the pipeline is idle.
- LM defaults come from the server (`--lm`, its environment and `.env`). Registering runs
  pickled code, so the server binds to localhost by default and needs `--token` (checked as a
  bearer token) for any other host. Both `tracepress serve` and `tp.connect` fall back to the
  `TRACEPRESS_TOKEN` environment variable, so the token needn't appear in commands or code. It refuses any request with an `Origin` header, which
  browsers send and clients don't, so a web page can't reach it, and takes pickles only as
  `application/octet-stream`.
- Endpoints: `POST /tables`, `GET /tables`, `POST /push`, `POST /register`, `GET /pipelines`,
  `DELETE /pipelines/{name}`, `GET /listen/{name}` (websocket), `GET /health`.

## Implementation status

Built and tested: the plan/runtime/event engine; `map`, `filter`, `select`, `explode`,
`group_by(...).reduce` (Python), `lm_map`, `lm_filter`, `lm_extract`, `lm_reduce` (with
tree merge and `emit="update"` / `tp.every(n)`), `lm_fold`; `collect` / `acollect` /
`to_pandas` / `tp.collect(*tables)` / `table.events()` / `from_rows` / `from_pandas`;
ATIF, Harbor, Claude Code, Codex and OpenTelemetry sources; the live OTLP receiver
(`tp.watch.otlp`); `tp.replay`; OTLP sinks (`tp.sinks.otlp`).

Batch-vs-replay equivalence (same keys and values) holds in the tests for reduces, folds
and provisional reduces under every fault setting. On the real Harbor sample (6 tasks,
546 LM calls) the replayed output is byte-identical to the batch output.

Not yet: `.start()`, time-based `tp.every("30s")`, user overrides for merge/fold
signatures, backpressure (queues are unbounded), retractions.

Streaming findings:

- **Duplicates are free.** Row-level LM operators skip a row already seen with the same
  key, version and values; groups do the same. Seen keys are forgotten when their prefix
  closes, so memory stays bounded by open groups.
- **No retractions.** If a provisional row explodes (`explode` / `lm_extract`) into more
  children than its final version, the extra children stay downstream. Explode only closes
  a row's children once the row is final.
- **Downstream LM operators run on every provisional row** they receive. That's the
  cascade cost noted in the design; `.filter(lambda r: r.final)` stops it.
- **One hung LM request stalls a whole fold**, because fold steps are sequential. See
  "LM latency and timeouts" below.

### LM latency and timeouts

Measured on GPT-6 Luna via OpenRouter, uncached, about 950 calls:

| Workload | p50 | p90 | p99 | max |
|---|---|---|---|---|
| per-step `lm_map` (concurrency 32) | 3.9s | 5.3s | 6.9s | 10.8s |
| fold steps (sequential per trial) | 5.7s | 8.1s | 14.5s | 14.5s |
| six-task failure analysis (maps + reduces) | 3.9s | 6.0s | 9.6s | 17.6s |

- Latency tracks output length: roughly 2s plus ~90 completion tokens per second. Luna
  spends 40–250 completion tokens on reasoning even for one-sentence answers.
- **Requests occasionally hang** (none in this sample, but earlier runs stalled for up to
  10 minutes, litellm's default timeout). A sequential fold over ~22 steps at ~6s/step takes
  ~2 minutes per trial even without hangs.
- **Timeouts are enforced by the executor** (`asyncio.wait_for`), not passed to the LM,
  because DSPy includes request kwargs in its cache key and changing a timeout would
  otherwise invalidate the cache. `request_timeout=30` (row calls, fold steps, running
  updates; ~2x the worst observed) and `reduce_timeout=120` (full reduces and merges,
  whose prompts can approach the chunk budget). A timed-out attempt is retried up to
  `timeout_retries=2` times; `tp.last_run()` counts `timeouts` and keeps a per-call
  `call_log` with `latency()` percentiles.
- Lower `reasoning_effort` was inconclusive: `minimal` medians of 1.8–4.0s vs 3.0–3.4s for
  the default across three runs, with provider variance as large as the effect. The default
  is unchanged; pass `tp.configure(lm=dspy.LM(..., reasoning_effort=...))` to try it.
- A close with no rows under it (e.g. the steps of a crashed trial) keeps its position
  relative to the source's preceding row, since there's no timestamp to place it by.
- `collect()` on a replay runs until the replay ends; on a truly live source it would never
  return, so live sources will need `.start()`.

Decisions made while building:

- **No default LM:** the user always picks one with `tp.configure(lm=...)` or a per-operator
  `lm=`, and a run without one fails before any call. Model strings are
  `provider:model` (`openrouter:openai/gpt-6-luna`, the suggested one,
  `portkey:<provider slug>/<model>`, or `typesafe:jev-latest` for decision-only stages). A string without a provider prefix is passed to
  `dspy.LM` as is. Keys are read from the environment or `.env`.
- **Telemetry:** one anonymous PostHog event per run (`telemetry.py`), on by default. It's
  built from an allowlist of counts, versions, gateway and model names, operator labels,
  source kinds and built-in pipeline names, and never includes data, prompt text or names
  from the plan. Off with `TRACEPRESS_TELEMETRY=0`, `DO_NOT_TRACK=1` or
  `tp.configure(telemetry=False)`, and automatically in CI and under pytest.
- **Output format:** DSPy's `JSONAdapter` by default; if a response can't be parsed, the
  call is retried with `XMLAdapter`. Without that fallback, a cached unparseable response
  fails the same call on every rerun.
- **Caching** uses DSPy's request cache; a fully cached rerun is byte-identical.
- **Errors:** LM operators default to `on_error="skip"` (logged and counted in
  `tp.last_run()`); `on_error="raise"` fails the run.

## Sources

Sources convert trace formats into the canonical trace schema and emit events.

- Many sources should eventually be supported (Harbor, generic agent traces, OpenTelemetry,
  webhooks, an in-process `tp.log_step(...)` hook, ...).
- **Group closure is the source's job.** For now the source says when a group is
  complete (e.g. a Harbor source knows the expected trial count from the job config).
  A dedicated Harbor source makes loading traces easy and emits closures correctly.
- **OPEN:** fallback for traces that die without finishing (idle timeout?).

### Source interface

Every source implements the same small interface, so the engine never special-cases a format:

```python
class Source(ABC):
    levels: tuple[str, ...]  # hierarchy, e.g. ("dataset", "task", "trial", "step")

    def tables(self) -> dict[str, Schema]: ...  # named tables and their schemas
    def events(self, table: str) -> AsyncIterator[Event]: ...  # RowAdded / Closed

    bounded: bool  # True = finite (batch), False = live
```

Readers live under `tp.read.*` (bounded) and `tp.watch.*` (live).

### Supported & planned sources

| Reader | Source | Hierarchy | Status |
|---|---|---|---|
| `tp.read.atif` | ATIF trajectories | trajectory > step | v1 |
| `tp.read.harbor` | Harbor job / trials dir | dataset > task > trial > step | v1 |
| `tp.read.claude_code` | Claude Code / Agent SDK session `.jsonl` | project > session > step (+ subagent sidechains) | v1 |
| `tp.read.codex` | Codex CLI rollout `.jsonl` | project > session > step | v1 |
| `tp.read.otel` | OpenTelemetry spans (GenAI, OpenInference, OpenLLMetry) as OTLP JSON | trace > span, trace > step | v1 |
| `tp.watch.otlp` | Live OTLP/HTTP receiver (protobuf or JSON) | trace > span, trace > step | v1 |
| `tp.read.dspy` | Native DSPy 3.5 RLM or tool-call history JSON | history > step > call | v1 |
| `tp.read.chatgpt` | ChatGPT conversation exports | conversation > message (branching tree) | planned |

OpenTelemetry and ChatGPT exports are trees of variable depth, not fixed levels. The
OpenTelemetry source keeps the tree flat (a `spans` table with `parent_span_id` and
`depth`, keyed by start order) and derives a `steps` table in the shared step convention
from the LLM and tool spans. Whether deeper trees need keys of their own (e.g. a nested
agent as a level) is still **OPEN**.

### ATIF and Harbor sources

Based on the example job in `example_harbor_jobs/trials/` (gitignored).

- `tp.read.atif(path)` reads any ATIF trajectory (the generic "agent traces" format).
- `tp.read.harbor(dir)` builds on it: steps from `agent/trajectory.json` (ATIF), trial
  metadata from `result.json` / `config.json`, tests from `verifier/ctrf.json`.

**Hierarchy:** `dataset > task > trial > step`. `job_id`, `agent` and `model` are columns,
not levels, so `group_by("task")` can compare approaches across jobs.

| Table | Grain | Columns |
|---|---|---|
| `trials` | trial | task, dataset, job_id, agent, model, agent_kwargs, reward, exception_type, cost_usd, tokens, started/finished/duration, n_steps |
| `steps` | step | step_id, source, message, tool_calls, observations (paired with their calls), metrics, timestamp, is_sidechain |
| `tool_calls` | step > call | function_name, arguments, result |
| `tests` | trial > test | per-test pass/fail from `ctrf.json` |

Handling:

- **Images** in tool results are dropped and replaced with `[image omitted]`.
- **Trials with no trajectory** (agent crashed) still produce a `trials` row with zero
  steps and the exception recorded.
- **Rewards** are normalized to float.
- **Subagents:** `is_sidechain` is exposed as a column; nesting is untested (none in the sample).

Streaming:

- **OPEN:** group closure for Harbor jobs (the sample has no job-level expected trial count).
  v1 is batch only for Harbor.
- `trajectory.json` appears to be written once, when the agent finishes, so live step-level
  streaming would need per-agent log tailing (e.g. Claude Code session `.jsonl`). Later.

### DSPy source

`tp.read.dspy(path)` takes one JSON file, a recursively searched directory, a glob, or a list of
files. Each file contains one nonempty native `result.history.model_dump_json()` object.

| Table | Grain | Columns |
|---|---|---|
| `histories` | `history` (path string) | `n_steps` (message count), `n_executions` (`entry` count), `outputs` (last message's output fields or `{}`) |
| `steps` | `history > step` (one-based message ordinal) | `kind` (`entry`, `extract_fallback` or `tools`), `turn_budget`, `fields`, `iteration` (native label or `None`), `variables_info`, `inputs`, `outputs`, `code`, shared step columns |
| `tool_calls` | `history > step > call` (zero-based request order within a turn) | `call_id`, `name`, `arguments`, `result`, `is_error`, `timestamp` (`None`) |

A native DSPy `ToolCalls` wrapper under any field name yields one `tools` step per turn,
even with zero requests. `fields` preserves all non-tool fields (`{}` for RLM).
Standalone tool turns leave `inputs` and `outputs` empty and keep fields named
`turn_budget` or `next_thought` in `fields` without promoting them to metadata.

ReAct turns use the canonical `tool_calls` field and a DSPy 3.5 turn budget. The reader
recognizes the budget text or a matching `turn_budget` output that replaced it during submission.
The last successful `submit` result must match the corresponding top-level output fields.
These fields supply `outputs` and, when nonempty, their JSON text supplies `message`.
The reader checks outputs before extracting metadata: a submitted `turn_budget` or
`next_thought` stays an output instead of supplying the step's `turn_budget` or `reasoning`.
A tool named `submit` alone does not identify a ReAct turn.

Requests appear in both `steps.tool_calls` and the `tool_calls` table. Results match by ID
within a turn. When both sides lack IDs, the reader pairs by exact tool name only if there
is one ID-less request and one ID-less result of that name in the turn. It never pairs by
position. Ambiguous matches, unmatched results, and contradictory records are rejected.
A request without a result has `result=None, is_error=None`, distinct from a recorded
successful null result (`result=None, is_error=False`). A history cannot mix tool turns
with RLM messages.

For RLM, keys before `repl_entry` are inputs; keys after it are outputs. `iteration` and `variables_info`
are exposed separately. Input/output dictionaries preserve order and JSON types without filling
in missing fields. Inline base64 media URLs are omitted. Entries use `code` as `message` and interpreter output as
`observation`. Fallbacks use the JSON text of `outputs` as `message`. Every step has
`source="agent"`; the reader does not infer extra steps, turns, timestamps, model, grades, or
parent links from the history.

During collection, an invalid or empty history raises `ValueError`; invalid messages identify
both the file and message index. Missing files raise `FileNotFoundError`. The bounded source
emits one `Closed` with the history key after each file, on each table.

### Sources define the tables

There is no universal "trial" or "step" primitive. The engine core knows only rows, keys
and closures. Each source declares:

- its **hierarchy levels** (e.g. Harbor: `dataset > task > trial > step`; a subagent-aware
  harness might also expose spans with `parent_id` / depth),
- the **named tables** it exposes (e.g. `src.table("trials")`, `src.table("steps")`), with schemas,
- **when each group closes**.

Sources should follow a small set of optional column-name conventions (`source`, `message`,
`tool_calls`, `error`, `timestamp`, `reward`, ...) so pipelines port between sources where
the data allows, but nothing in the engine depends on them.

### Coding-agent session sources

`tp.read.claude_code()` and `tp.read.codex()` read the sessions those agents keep on disk
(`~/.claude/projects`, `~/.codex/sessions` by default). Both take `project=` (a substring
of the working directory) and `limit=` (the N most recently active sessions).

**Hierarchy:** `project > session > step`. The project is the session's working directory.

| Table | Grain | Columns |
|---|---|---|
| `sessions` | session | prompt, cwd, git branch, model, started/finished/duration, n_steps, n_tool_errors, token counts, path; Claude Code adds title, version, entrypoint, n_subagents; Codex adds git commit, repository, reasoning effort, CLI version |
| `steps` | step | the ATIF step columns, plus `agent_id` (the subagent, else None) |
| `tool_calls` | step > call | name, arguments, result, is_error, timestamp, agent_id |

Handling:

- **Claude Code** writes one line per content block; lines sharing a `message.id` become
  one step, thinking goes to `reasoning`, and tool results are paired with their calls by id.
  Subagent transcripts (`<session>/subagents/agent-*.jsonl`) are steps of the same session
  with `is_sidechain=True`. Harness messages (`isMeta`, compaction summaries) are
  `source="system"`. Attachments, titles and request logs are skipped.
- **Codex**: one model response (reasoning, message, tool calls) is one step. Outputs are
  paired by `call_id`, and a non-zero exit code sets `is_error`. Injected context
  (`<environment_context>`, AGENTS.md, developer messages) is `source="system"`. `event_msg`
  lines repeat the response items, so only their token counts are read. The older bare
  rollout format is read too.
- A torn last line (a session still being written) is skipped.

### OpenTelemetry sources

`tp.read.otel(path)` reads OTLP JSON (the collector's file exporter, one request per line),
a single OTLP document, or the Python SDK's `ConsoleSpanExporter` output.
`tp.watch.otlp(port=4318)` is the live version: an OTLP/HTTP receiver at `/v1/traces` that
takes protobuf (decoded in-house, no extra dependency) or JSON, gzipped or not.

| Table | Grain | Columns |
|---|---|---|
| `traces` | trace | root name, service_name, model, input/output (OpenInference), status, error, timing, n_spans, n_llm_calls, n_tool_calls, n_errors, tokens |
| `spans` | trace > span | span_id, parent_span_id, depth, name, span_type (llm/tool/agent/other), kind, model, timing, status, error, tokens, attributes, events |
| `steps` | trace > step | the ATIF step columns, plus service_name, agent_name, span_id, error |
| `tool_calls` | trace > step > call | name, arguments, result, is_error, timestamp, service_name |

How steps are built (`TraceSteps`): an LLM span becomes an agent step (output text,
reasoning, requested tool calls), after a user step for each new user message in its input
(system prompts are not steps). An LLM call resends the conversation so far, so a user
message after the input's last assistant message is new only when the input has more user
messages with its text than the trace has user steps with it. A user who repeats earlier
text gets a new step; a call that trims or resends the history adds none. A tool span fills
in the result of the call that asked for it, by call id or else by tool name; a tool span
nobody asked for is a step of its own.
Results that only show up in the next LLM call's input (tool messages) fill calls too.
Messages are read from `gen_ai.input/output.messages`, OpenInference's
`llm.input/output_messages.N.*`, OpenLLMetry's `gen_ai.prompt/completion.N.*`, the older
GenAI span events, or as a last resort `input.value` / `output.value`.
GenAI media parts (`blob`, `uri`, `file`) are dropped and replaced with `[image omitted]`,
or `[audio omitted]` / `[video omitted]` for other modalities.

Live closure: steps stream as they complete (all calls answered, or the same agent made its
next LLM call). A trace closes `settle` seconds (default 2) after its root span arrives, or
after `idle_timeout` (default 300) seconds of silence, and only then are its `traces` and
`spans` rows emitted. Spans for a trace closed less than `idle_timeout` seconds ago are
dropped; the receiver then forgets the trace, so a span later than that starts it anew and
it closes again as a second `traces` row with the same key. Live spans arrive in
end order, so an enclosing agent span arrives after its steps; `agent_name` is then only
set when the LLM span carries `gen_ai.agent.name` itself.

### Simulated streams (replay)

`tp.replay(source, ...)` turns any bounded source into a live one, for testing streaming
without a live system:

```python
live = tp.replay(tp.read.harbor("example_harbor_jobs/trials"), speed=100, seed=0)
```

- **Timing:** rows are emitted in timestamp order (ATIF step timestamps, trial
  `started_at`), so trials overlap the way they actually ran. `speed=100` is 100× real
  time; `speed=None` is as fast as possible but keeps the interleaving.
- **Closures:** a trial closes after its last step (its row, with reward, is emitted at
  close); a task closes after all its trials; the dataset closes at the end.
- **Fault injection** for testing edge cases: `drop_closes=0.05` (traces that never
  finish), `shuffle_within=2` (out-of-order steps), `duplicates=0.01`.
- **Equivalence check:** with the LLM cache warm, a pipeline run on `tp.replay(src)` must
  produce the same final rows as the same pipeline on `src`. This is the main
  correctness test for the streaming engine.

## Engine architecture

```
 Python API        Table objects (immutable, lazy)
 Logical plan      DAG of operator nodes + schemas, validated at build time
 Physical plan     concrete strategies (batch tree-reduce vs streaming fold, ...)
 Runtime           one async event-driven dataflow engine
 LM executor       shared DSPy calls: concurrency, rate limits, retries, cache
```

- **Rows**: `Row(key, values, final, version)`. `key` is a tuple of `(level, id)` pairs;
  a table's **grain** is its list of levels.
- **Schemas** are inferred from signatures at build time, so unknown columns and invalid
  grain changes fail before any LLM call.
- **The plan is a DAG**; shared upstream nodes run once (`tp.run([a, b], ...)`).

### Events and closure

`RowAdded(row)`, `RowUpdated(row)` (same key, higher version), `Closed(prefix)`.

- `Closed(prefix)` is a key-based watermark: no more rows will arrive under that prefix.
- Row-level operators forward a close only after their in-flight LLM calls under that
  prefix have finished (a close must never overtake its rows).
- Reduces buffer (or fold) per group and emit when the group closes.
- A group keyed on non-hierarchy fields closes when the smallest hierarchy prefix that
  contains it closes. A group that can never close (e.g. global `group_by("agent")` on an
  endless stream) triggers a warning.
- Folds process each group in order (reorder buffer by index); groups run concurrently.

### Batch vs streaming

One runtime, one set of semantics. Only the source and the physical plan differ:
batch reduces see whole groups (tree-reduce, `emit` ignored); streaming reduces buffer or fold.

- `.collect()` runs until all sources are exhausted and closed, and returns `list[Row]`
  containing only final rows. Rows support attribute access (`row.summary`) and keep
  their full `key` for lineage.
- `.to_pandas()` returns a DataFrame with key levels as columns.
- `tp.from_rows(rows)` / `tp.from_pandas(df)` turn results back into a static source, so
  expensive lower levels can be computed once and higher levels iterated on.
- `.start(sink)` runs in the background and returns a handle (`stop()`, `status()`, awaitable).

### Lifecycles

State is kept as plain data next to the code that uses it; there is no state machine framework.
A lifecycle gets an explicit name only when someone outside its code needs to see it, or when an
unnamed state has caused a bug.

**Run** (`RunStats.status`, read through `tp.last_run()`):

```
running -> completed          every source ended; skipped rows still count as completed
        -> failed             an Exception ended it (a stop-the-run LM error, on_error="raise", a source error)
        -> cancelled          Ctrl-C, a cancelled task, or leaving table.events() early
```

Ending, in any of these ways, cancels the run's spawned work (including queued LM calls) and waits for
its sources to release what they hold, so a port is free once the run has ended. `table.events()`
delivers what was already queued and then raises a failed run's error. Fold and running-reduce
workers are ordinary spawned work: their failures stop the run at once too.

**OTLP receiver:** stopped -> starting -> listening -> stopped. Tables starting together share one
server. Stopping closes open exporter connections, which would otherwise hold it open forever.

**Named by the existing data, and tested, so left as they are:**

| Lifecycle | Where | States |
|---|---|---|
| Row | `Row.final`, `Row.version` | provisional -> final; consumers keep the newest version |
| Group | `GroupOp.groups` | open -> finishing (popped) -> emitted; `dirty` / `invalidated_at` rewind its fold |
| OTLP trace | `_Trace`, `OTLPSource.closed` | open -> root seen -> closed (late spans dropped) -> forgotten after `idle_timeout` |
| Agent step | `TraceSteps` (`_open`, `_done`, `released`) | waiting on calls -> ready -> released, in order |
| LM call | `Executor.call`, `_predict` | linear retries, then adapter fallbacks, then the bare-text answer |
| Telemetry | `telemetry.mode()` | off / debug / on, from settings in precedence order |

Known limits: a row arriving after its group closed reopens the group, because `Closed` is trusted
rather than enforced (enforcing it means remembering every closed key).

### Execution and LM calls

- **Parallelism = many concurrent LM calls** in one async process, bounded by per-provider /
  per-model rate limits (requests and tokens per minute, adaptive backoff on 429s).
  Multi-machine execution is not planned.
- Model and DSPy module are configurable per operator (`lm=...`, `module=...`).
- **Persistent LLM cache** keyed on (signature, inputs, model, module).
- **Fault tolerance = replay + cache**: re-run the source; completed calls are cache hits.
  No operator-state checkpointing in v1.
- Later: provider batch APIs for batch mode (cheaper, higher latency).

## Open questions

- **OPEN:** idle-timeout fallback for traces that never close (`tp.watch.otlp` has its own).
- **OPEN:** streaming group closure for Harbor jobs.
- **OPEN:** mapping variable-depth span trees onto keys beyond the flat `spans` table (nested agents, ChatGPT branches).
- **OPEN:** how far provisional (running) reduce results drift from the full reduce on close.
- `requires-python` must be raised to >=3.10 for DSPy.
