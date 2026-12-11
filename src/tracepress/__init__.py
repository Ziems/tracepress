"""TracePress: LLM-powered map/reduce over agent traces, for batch and streaming data."""

from . import pipelines, read, sinks, watch
from .adapters import Adapter, from_pandas, from_rows, replay
from .lm import LM, configure
from .plan import GroupedTable, Table, acollect, ato, collect, every, rows_to_pandas, to
from .prompts import Prompt, prompt
from .rows import Closed, Row, RowAdded, RowUpdated
from .schema import Schema
from .server import connect
from .sinks import Sink


def last_run():
    """Stats (LM calls, tokens, errors, time) for the most recent run, even one still going.

    `.status` is "running", "completed", "failed" or "cancelled"; `.error` is what ended it.
    """
    from . import runtime

    return runtime.last_run


__all__ = [
    "LM",
    "Adapter",
    "Closed",
    "GroupedTable",
    "Prompt",
    "Row",
    "RowAdded",
    "RowUpdated",
    "Schema",
    "Sink",
    "Table",
    "acollect",
    "ato",
    "collect",
    "configure",
    "connect",
    "every",
    "from_pandas",
    "from_rows",
    "last_run",
    "pipelines",
    "prompt",
    "read",
    "replay",
    "rows_to_pandas",
    "sinks",
    "to",
    "watch",
]
