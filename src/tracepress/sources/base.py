"""The source interface every input implements, plus in-memory sources and shared source helpers."""

from __future__ import annotations

import glob
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from ..plan import Node, Table
from ..rows import Closed, Event, Key, Row, RowAdded, sort_key
from ..schema import Schema

IMAGE_PLACEHOLDER = "[image omitted]"

STEP_COLUMNS: dict[str, Any] = {
    "source": str,  # "user" | "agent" | "system"
    "message": str,
    "reasoning": str,
    "tool_calls": list,  # [{id, name, arguments, result}]
    "observation": str,  # results not matched to a tool call
    "model_name": str,
    "timestamp": str,
    "metrics": dict,
    "is_sidechain": bool,
}

# What `step` means as an LM input (`"step -> summary"`): the step's content, without bookkeeping.
STEP_RECORD = ("source", "message", "reasoning", "tool_calls", "observation")

TOOL_CALL_COLUMNS: dict[str, Any] = {"name": str, "arguments": dict, "result": str, "timestamp": str}

_SCALAR_TYPES = (bool, int, float, str, list, dict)


class Source(ABC):
    """A source of rows. Sources decide their own hierarchy, tables and closures."""

    levels: tuple[str, ...]
    bounded: bool = True  # False for live sources

    @abstractmethod
    def tables(self) -> dict[str, Schema]: ...

    @abstractmethod
    def events(self, table: str) -> AsyncIterator[Event]:
        """RowAdded / Closed events for one table. A bounded source's iterator ends."""

    def table(self, name: str) -> Table:
        tables = self.tables()
        if name not in tables:
            raise KeyError(f"{type(self).__name__} has no table {name!r}; tables: {sorted(tables)}")
        from ..runtime import SourceOp

        return Table(Node(lambda: SourceOp(self, name), None, tables[name], f"{type(self).__name__}.{name}"))

    def __getattr__(self, name: str) -> Table:
        # `src.steps` for `src.table("steps")`. Only called when normal lookup fails.
        if name.startswith("_") or self.__dict__.get("_finding_table"):
            raise AttributeError(name)
        self.__dict__["_finding_table"] = True  # tables() may itself look up a missing attribute
        try:
            tables = self.tables()
        except AttributeError:
            raise AttributeError(name) from None
        finally:
            del self.__dict__["_finding_table"]
        if name in tables:
            return self.table(name)
        raise AttributeError(f"{type(self).__name__} has no attribute or table {name!r}; tables: {sorted(tables)}")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(tables={sorted(self.tables())})"


class RowsSource(Source):
    """Rows already in memory, e.g. the results of an earlier `collect()`."""

    def __init__(self, rows: Iterable[Row], schema: Schema):
        self.rows = sorted(rows, key=lambda r: sort_key(r.key))
        self.schema = schema
        self.levels = schema.levels

    def tables(self) -> dict[str, Schema]:
        return {"rows": self.schema}

    async def events(self, table: str) -> AsyncIterator[Event]:
        prefixes: set[Key] = set()
        for row in self.rows:
            yield RowAdded(row)
            prefixes.update(row.key[:i] for i in range(1, len(row.key)))
        # Every row is already here, so every group is complete. Close deepest first.
        for prefix in sorted(prefixes, key=lambda p: (-len(p), sort_key(p))):
            yield Closed(prefix)


def _infer_type(values: Iterable[Any]) -> Any:
    seen = {type(v) for v in values if v is not None}
    if not seen:
        return Any
    if seen == {int, float}:
        return float
    if len(seen) == 1:
        t = next(iter(seen))
        return t if t in _SCALAR_TYPES else Any
    return Any


def from_rows(rows: Iterable[Row], schema: Schema | None = None) -> Table:
    """Turn collected rows back into a static source."""
    rows = list(rows)
    if schema is None:
        levels = tuple(level for level, _ in rows[0].key) if rows else ()
        names = list(dict.fromkeys(c for row in rows for c in row.values))
        columns = {c: _infer_type(row.values.get(c) for row in rows) for c in names}
        schema = Schema(levels, columns)
    return RowsSource(rows, schema).table("rows")


def _pandas_type(series) -> Any:
    import pandas as pd

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return bool
    if pd.api.types.is_integer_dtype(dtype):
        return int
    if pd.api.types.is_float_dtype(dtype):
        return float
    if pd.api.types.is_string_dtype(dtype):
        return str
    return Any


def from_pandas(df, levels: list[str]) -> Table:
    """Turn a DataFrame into a static source; `levels` are the key columns, outermost first."""
    rows = []
    for record in df.to_dict("records"):
        key = tuple((level, record.pop(level)) for level in levels)
        rows.append(Row(key, record))
    columns = {c: _pandas_type(df[c]) for c in df.columns if c not in levels}
    return RowsSource(rows, Schema(tuple(levels), columns)).table("rows")


# --- Shared helpers for file- and trace-based sources -----------------------------------


def find_files(
    path: str | Path | Iterable[str | Path],
    patterns: str | tuple[str, ...],
    skip: Callable[[Path], bool] = lambda p: False,
) -> list[Path]:
    """Resolve a file, a directory (searched for `patterns`), a glob, or an iterable of paths."""
    pats = (patterns,) if isinstance(patterns, str) else patterns
    if not isinstance(path, (str, Path)):
        return sorted(Path(x).expanduser() for x in path if not skip(Path(x).expanduser()))
    p = Path(path).expanduser()
    if p.is_file():
        return [] if skip(p) else [p]
    if p.is_dir():
        return sorted({f for pat in pats for f in p.rglob(pat) if not skip(f)})
    return sorted(Path(x) for x in glob.glob(str(p), recursive=True) if not skip(Path(x)))


def parse_iso_seconds(value: object) -> float | None:
    """A timestamp as epoch seconds: a number, a datetime, or an ISO 8601 string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def duration_s(start: str | None, end: str | None) -> float | None:
    s, e = parse_iso_seconds(start), parse_iso_seconds(end)
    return None if s is None or e is None else e - s


def parse_arguments(value: Any) -> Any:
    """Decode JSON-encoded tool arguments; wrap non-dict values in `{"input": value}`."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
    return value if isinstance(value, dict) or value is None else {"input": value}


def emit_step_events(
    prefix: Key,
    steps: list[dict[str, Any]],
    table: str,
    *,
    start: int = 1,
    call_extra: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> Iterator[Event]:
    """Yield `steps` or `tool_calls` events for step dicts numbered from `start`."""
    for i, step in enumerate(steps, start=start):
        key = (*prefix, ("step", i))
        if table == "steps":
            yield RowAdded(Row(key, step))
            continue
        for j, call in enumerate(step["tool_calls"]):
            extra = call_extra(step, call) if call_extra else {}
            yield RowAdded(
                Row(
                    (*key, ("call", j)),
                    {
                        "name": call["name"],
                        "arguments": call["arguments"],
                        "result": call["result"],
                        "timestamp": step["timestamp"],
                        **extra,
                    },
                )
            )
        yield Closed(key)
