"""How events and table schemas travel between clients and the server: plain JSON."""

from __future__ import annotations

from typing import Any

from ..rows import Closed, Event, Key, Row, RowAdded, RowUpdated, json_safe
from ..schema import Schema

_TYPES: dict[str, Any] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "dict": dict,
    "list": list,
    "object": object,
}
_TYPE_NAMES: dict[Any, str] = {t: name for name, t in _TYPES.items()}


def _key(key: Key) -> list:
    return [[level, ident] for level, ident in key]


def _unkey(data: list) -> Key:
    return tuple((level, ident) for level, ident in data)


def encode(event: Event, table: str | None = None) -> dict[str, Any]:
    if isinstance(event, Closed):
        out: dict[str, Any] = {"kind": "closed", "prefix": _key(event.prefix)}
    else:
        row = event.row
        out = {
            "kind": "updated" if isinstance(event, RowUpdated) else "added",
            "key": _key(row.key),
            "values": json_safe(row.values),
            "final": row.final,
            "version": row.version,
        }
    if table is not None:
        out["table"] = table
    return out


def decode(data: dict[str, Any]) -> Event:
    if data["kind"] == "closed":
        return Closed(_unkey(data["prefix"]))
    row = Row(_unkey(data["key"]), data.get("values", {}), data.get("final", True), data.get("version", 0))
    return RowUpdated(row) if data["kind"] == "updated" else RowAdded(row)


def encode_schema(schema: Schema) -> dict[str, Any]:
    columns = None if schema.columns is None else {k: _TYPE_NAMES.get(t, "any") for k, t in schema.columns.items()}
    return {
        "levels": list(schema.levels),
        "columns": columns,
        "grain": dict(schema.grain),
        "record": None if schema.record is None else list(schema.record),
    }


def decode_schema(data: dict[str, Any]) -> Schema:
    raw = data.get("columns")
    columns = None if raw is None else {k: _TYPES.get(t, Any) for k, t in raw.items()}
    record = data.get("record")
    return Schema(
        tuple(data["levels"]),
        columns,
        {k: int(v) for k, v in (data.get("grain") or {}).items()},
        None if record is None else tuple(record),
    )
