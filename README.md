<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ziems/tracepress/main/assets/tracepress-wide-dark.png">
    <img alt="TracePress. Squeeze all the juice from your traces" src="https://raw.githubusercontent.com/Ziems/tracepress/main/assets/tracepress-wide-light.png" width="70%">
  </picture>
</p>

<p align="center">
  <a href="https://docs.tracepress.ai"><img alt="Docs" src="https://img.shields.io/badge/docs-tracepress.ai-E0661A"></a>
  <a href="https://pypi.org/project/tracepress/"><img alt="PyPI" src="https://img.shields.io/pypi/v/tracepress"></a>
  <a href="https://pypi.org/project/tracepress/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/tracepress"></a>
  <a href="https://github.com/Ziems/tracepress/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/Ziems/tracepress/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/Ziems/tracepress/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/Ziems/tracepress"></a>
</p>

<h3 align="center">Extract insights from gigabytes of agent traces in a few lines of Python</h3>

TracePress runs **LLM-powered map/reduce over your agent traces**. Point it at trajectories and ask
*why did these runs fail?*, *which commands break most often?* or *is this agent stuck right now?*
The same pipeline runs on a finished batch or a live stream, and it's built on [DSPy](https://dspy.ai).

-----

:fire: *News* :fire:

- [Dec 2026] **Live Agent Monitoring in a Dashboard**: five coding agents on Terminal-Bench, monitored in Grafana as they run: [**live demo**](https://dashboard-demo.tracepress.ai) · [**code**](https://github.com/Ziems/tp-live-agent-monitoring)
- [Dec 2026] **Sinks: send results to Grafana, Langfuse or any OpenTelemetry backend**, next to the traces they're about: [**docs**](https://docs.tracepress.ai/guides/sinks)
- [Nov 2026] **Lineage, cached reruns, GEPA prompt tuning and `tracepress serve`**: [**docs**](https://docs.tracepress.ai/quickstart#drill-down-and-rerun)
- [Oct 2026] **TypeSafe's Jev is supported**: matches GPT-6-luna on Who&When Pro at about a third of the cost: [**docs**](https://docs.tracepress.ai/guides/models#jev)
- [Oct 2026] **Hierarchical Map Reduce for Trace Science**: [**blog**](https://noahziems.com/trace-science)

## Overview

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ziems/tracepress/main/assets/architecture-dark.svg">
    <img alt="TracePress architecture: sources flow into the unified TracePress engine for offline bulk map/reduce or live streaming folds, then export to Grafana, Datadog, pandas, live events, or custom sinks" src="https://raw.githubusercontent.com/Ziems/tracepress/main/assets/architecture-light.svg" width="100%">
  </picture>
</p>

TracePress **makes trace analysis a few lines of code**
- `lm_map`, `lm_reduce` and `lm_fold` over steps, trials and tasks
- One-line DSPy signatures: `"source, message, tool_calls -> what_happened, is_mistake: bool"`
- Results as plain rows, pandas with `.to_pandas()`, or straight into Grafana/Datadog with `.to(tp.sinks.grafana())` / `.to(tp.sinks.datadog())`

TracePress **runs the same pipeline on a batch or a live stream**
- Replay finished runs as a stream with `tp.replay`
- Receive traces live from any OTLP exporter with `tp.watch.otlp()`
- Keep pipelines running on a server with [`tracepress serve`](https://docs.tracepress.ai/guides/live#keep-pipelines-running-on-a-server)
- Send results to Grafana, Langfuse or any OpenTelemetry backend with [`tp.sinks.otlp()`](https://docs.tracepress.ai/guides/sinks)

TracePress **traces every answer back**
- Drill from any summary down to the exact steps behind it
- Rerun with an edit, and only the reduces above it make new LM calls
- Tune a step's prompt against your labels with GEPA

TracePress **is cheap where it can be**
- [Jev](https://docs.tracepress.ai/guides/models#jev) for yes/no, pick-one and score stages
- Reruns come from the cache, so you only pay for prompts that changed
- Every run reports its LM calls, tokens and cost

Install with uv (or pip):

```bash
uv add tracepress
```

```python
import tracepress as tp

tp.configure(lm="openrouter:openai/gpt-6-luna")  # needs OPENROUTER_API_KEY
```

Or let your coding agent build the pipelines. TracePress ships skills for Claude Code, Codex,
Cursor and others:

```bash
npx skills add Ziems/tracepress
```

**Works with:** [Harbor](https://github.com/harbor-framework/harbor) jobs, ATIF trajectories,
Claude Code and Codex sessions, DSPy RLM and tool-call histories, and OpenTelemetry (GenAI conventions, OpenInference, OpenLLMetry),
from files or live. **Models:** OpenRouter, Portkey, TypeSafe's Jev, locally hosted models
(Ollama, vLLM), or anything DSPy supports.

## Getting started

[Install TracePress and run your first pipeline](https://docs.tracepress.ai/quickstart) in a few
minutes, then [point it at your own traces](https://docs.tracepress.ai/guides/sources).

## TracePress in 1 minute

Find out why runs in a [Harbor](https://github.com/harbor-framework/harbor) job failed, and what
the failures have in common per task:

```python
src = tp.read.harbor("jobs/my-job")
# failed_tests and failed_runs are small reduces: see examples/failure_modes.py

notes = src.steps.lm_map(
    "source, message, reasoning, tool_calls, observation -> what_happened, is_mistake: bool",
    instructions="Summarize this step ...",
)

per_trial = (
    notes.join(src.trials, on="trial")
    .join(failed_tests, on="trial")
    .group_by("trial")
    .lm_reduce(
        "instruction, reward, failed_tests, what_happened, is_mistake -> summary, failure_mode",
        instructions="Explain the failure using the failed tests ...",
    )
)

per_task = (
    per_trial.join(failed_runs, on="task")
    .group_by("task")
    .lm_reduce(
        "task, failed_runs, summary, failure_mode, reward -> common_failures: list[str], what_passing_runs_did_differently",
        instructions="Say what the agent was supposed to do and what it did ...",
        module=dspy.ChainOfThought,
    )
)
```

TracePress then:
1. Summarizes every step: its message, reasoning, tool calls and output.
2. Rolls the steps up per trial, next to the task, the reward and the verifier's failed tests.
3. Compares the passing and failing runs of each task.
4. Caches every LM call, so reruns only pay for prompts that changed.
5. Keeps each row's key, so you can drill from any summary back to its steps.

On the sample job (10 trials, 173 LM calls, $0.03), part of the output reads:

> **embedding-drift-monitor** (4 of 5 runs passed)
>
> - ✗ The agent was supposed to make pairwise cosine calculations match the reference values, but
>   the implementation returned mismatched values and failed the corresponding test. (1 of 1 failed runs)
> - ✓ Passing runs tested behavior across stable, drifting, and zero-containing data ... and verified
>   that stable data avoided false alerts while clear drift was detected.

## Runnable examples

[examples/](https://github.com/Ziems/tracepress/tree/main/examples) has runnable scripts. Run them
on your own Harbor job, such as one from
`harbor run -d terminal-bench-sample@2.0 -a claude-code -m anthropic/claude-opus-5-5`.

| Task | Examples |
|---|---|
| DSPy RLM | [Download published GraphWalks traces](https://huggingface.co/datasets/jucamohedano/dspy-rlm-graphwalks-traces) and [explore them offline](examples/explore_dspy.py). Add `--analyze --verbose` to see lineage and original code. |
| DSPy ReAct | [Download HoVer search histories](https://huggingface.co/datasets/jucamohedano/dspy-react-hover-traces) and [compare supporting-page recall with verdict accuracy](examples/explore_dspy_tools.py) offline. Add `--analyze --verbose` to trace search strategies back to individual queries. |
| Failure analysis | [Failure modes per task](https://github.com/Ziems/tracepress/blob/main/examples/failure_modes.py) |
| Live monitoring | [Running notes per trial](https://github.com/Ziems/tracepress/blob/main/examples/live_monitor.py), [Pipelines on a server](https://docs.tracepress.ai/guides/live#keep-pipelines-running-on-a-server) |
| Prompt tuning | [GEPA on step kinds](https://github.com/Ziems/tracepress/blob/main/examples/optimize_step_kinds.py) |
| Walkthrough | [A whole analysis, saved with its outputs](https://github.com/Ziems/tracepress/blob/main/examples/explore_results.ipynb) |

## Learn more

Read the [docs](https://docs.tracepress.ai), the [Trace Science post](https://noahziems.com/trace-science),
and [case studies](https://tracepress.ai) from teams using TracePress.

## Questions and feedback

Bugs, feature requests and questions are all welcome as
[GitHub issues](https://github.com/Ziems/tracepress/issues/new).

## Contributing

Bug reports, fixes, and new trace sources or sinks are welcome—the `tracepress-add-source` and
`tracepress-add-sink` skills walk a coding agent through adding one. See
[CONTRIBUTING.md](https://github.com/Ziems/tracepress/blob/main/CONTRIBUTING.md) to set up and
open a pull request.

```bash
uv sync
uv run pytest
```

## Acknowledgements

This project is inspired by similar work applying semantic operators and map/reduce to data and
agent traces:

- [LOTUS](https://github.com/lotus-data/lotus) by Liana Patel et al., whose semantic operators
  (LLM-based map, reduce and filter) run semantic operations over pandas DataFrames.
- [DocETL](https://github.com/ucbepic/docetl) by Shreya Shankar, Tristan Chambers, Tarak Shah,
  Aditya G. Parameswaran and Eugene Wu (*DocETL: Agentic Query Rewriting and Evaluation for Complex
  Document Processing*, VLDB 2025, [arXiv:2410.12189](https://arxiv.org/abs/2410.12189)).
- [Quail](https://github.com/fsdatalab/quail) by the Full Stack Data Lab at Carnegie Mellon
  University, an open-source inference engine for AI functions in SQL.
- [Harbor](https://github.com/harbor-framework/harbor), whose `harbor jobs summarize` command
  summarizes agent trajectories from evaluation runs.

## Citation

If you find this useful, feel free to cite:

```bibtex
@article{ziems2026tracescience,
  author = {Ziems, Noah},
  title  = {Hierarchical Map Reduce for Trace Science},
  year   = {2026},
  note   = {https://noahziems.com/trace-science},
}
```
