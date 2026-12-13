"""TracePress: LLM-powered map/reduce over agent traces, for batch and streaming data."""

from importlib.metadata import PackageNotFoundError, version

from . import pipelines, read, sinks, watch
from .lm import LM, configure
from .plan import GroupedTable, Table, acollect, ato, collect, every, rows_to_pandas, to
from .rows import Closed, Row, RowAdded, RowUpdated
from .schema import Schema
from .server import connect
from .sinks import Sink
from .sources import Source, from_pandas, from_rows, replay

try:
    __version__ = version("tracepress")
except PackageNotFoundError:
    __version__ = "unknown"


def last_run():
    """Stats (LM calls, tokens, errors, time) for the most recent run, even one still going.

    `.status` is "running", "completed", "failed" or "cancelled"; `.error` is what ended it.
    """
    from . import runtime

    return runtime.last_run


__all__ = [
    "LM",
    "Closed",
    "GroupedTable",
    "Row",
    "RowAdded",
    "RowUpdated",
    "Schema",
    "Sink",
    "Source",
    "Table",
    "__version__",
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
    "read",
    "replay",
    "rows_to_pandas",
    "sinks",
    "to",
    "watch",
]
