"""The lazy Table API. Each method adds a node to the logical plan and checks it.

Name checks happen here, at build time, so a typo in a signature fails before any LM call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import dspy

from . import lm as lm_config
from . import operators as ops
from . import prompts, runtime, telemetry
from . import signatures as sigs
from .rows import Key, Row
from .schema import Schema
from .signatures import SigLike

if TYPE_CHECKING:
    from .optimize import OptimizeReport


@dataclass(eq=False)
class Node:
    make: Callable[[], ops.Operator]
    parent: Node | None
    schema: Schema
    label: str
    pipeline: str | None = None  # set on the output nodes of built-in pipelines, for telemetry
    others: tuple[Node, ...] = ()  # further inputs, e.g. the right side of a join
    spec: LMSpec | None = None  # set on LM nodes, so `optimize` can rebuild them with new instructions


@dataclass(frozen=True)
class LMSpec:
    """How an LM node was made, so it can be rebuilt with different instructions."""

    op: str  # "lm_map", "lm_filter", "lm_extract", "lm_reduce" or "lm_fold"
    text: str  # the instructions it was built with
    outputs: tuple[str, ...]
    remake: Callable[[Table, str], Table]  # (input table, instructions) -> the same node, rebuilt
    prompt: prompts.Prompt | None = None  # a live prompt it follows instead, if any

    @property
    def instructions(self) -> str:
        """What the node runs with now: a live prompt's current text, else the text it was built with."""
        return self.prompt.text if self.prompt is not None else self.text


class Table:
    optimize_report: OptimizeReport

    def __init__(self, node: Node):
        self._node = node

    @property
    def schema(self) -> Schema:
        return self._node.schema

    def __repr__(self) -> str:
        cols = "?" if self.schema.columns is None else ", ".join(self.schema.columns)
        return f"Table[{' > '.join(self.schema.levels)}]({cols})"

    def _then(self, make, schema: Schema, label: str, spec: LMSpec | None = None) -> Table:
        return Table(Node(make, self._node, schema, label, spec=spec))

    @property
    def instructions(self) -> str | None:
        """The instructions this table's LM step runs with (None if it isn't an LM step)."""
        return self._node.spec.instructions if self._node.spec else None

    # --- Plain Python operators ---------------------------------------------------------

    def map(self, fn: Callable[[Row], dict[str, Any]], columns: dict[str, Any] | None = None) -> Table:
        """Add or replace columns with `fn(row) -> dict`. Pass `columns` to keep schema checks."""
        clash = [c for c in columns or () if c in self.schema.levels]
        if clash:
            raise ValueError(f"map: column(s) {clash} would shadow key level(s) of the same name")
        # `fn` may overwrite any column, so only columns it declares keep their grain.
        grain = {c: d for c, d in self.schema.grain.items() if columns is not None and c not in columns}
        schema = replace(self.schema, columns=None, grain=grain)
        if columns is not None and self.schema.columns is not None:
            schema = replace(schema, columns={**self.schema.columns, **columns})
        return self._then(lambda: ops.MapOp(fn), schema, "map")

    def filter(self, pred: Callable[[Row], bool]) -> Table:
        return self._then(lambda: ops.FilterOp(pred), self.schema, "filter")

    def select(self, *columns: str) -> Table:
        self.schema.require(columns, "select")
        known = self.schema.columns or {}
        record = tuple(c for c in self.schema.record if c in columns) if self.schema.record is not None else None
        schema = Schema(
            self.schema.levels,
            {c: known.get(c, Any) for c in columns if c not in self.schema.levels},
            {c: d for c, d in self.schema.grain.items() if c in columns},
            record or None,
        )
        return self._then(lambda: ops.SelectOp(list(columns)), schema, "select")

    def explode(self, column: str, level: str | None = None, keep: tuple[str, ...] = ()) -> Table:
        """One row per element of a list column, one level deeper. Elements land in a column named `level`."""
        self.schema.require([column, *keep], "explode")
        level = level or column.rstrip("s")
        known = self.schema.columns or {}
        schema = Schema(
            (*self.schema.levels, level), {**{k: known.get(k, Any) for k in keep}, level: Any}, self._kept_grain(keep)
        )
        return self._then(lambda: ops.ExplodeOp(column, level, list(keep)), schema, "explode")

    def _kept_grain(self, keep) -> dict[str, int]:
        depth = len(self.schema.levels)
        return {k: min(self.schema.grain.get(k, depth), depth) for k in keep}

    def join(
        self,
        other: Table,
        on: str | Sequence[str],
        *,
        how: str = "left",
        columns: Sequence[str] | None = None,
        suffix: str | None = None,
    ) -> Table:
        """Add the columns of `other`'s matching row to each row. Each row matches at most one.

        `on` names what to match on:
        - a key level of both tables, e.g. `src.steps.join(src.trials, on="trial")`. `other`'s
          levels must be a prefix of this table's, and the match is on the whole key down to that
          level (a step's own trial). Rows stream through as soon as their match arrives.
        - one or more columns (or levels) that both tables have, e.g.
          `trials.join(task_info, on="task_name")`. `other` must have one row per value. Rows
          wait until `other` has been read to the end, so use this for lookup tables, not for
          LM output you want to see as it streams.

        `how="left"` keeps rows with no match, unchanged; `how="inner"` drops them. `columns`
        picks which of `other`'s columns to add (default: all). A column both tables have is an
        error, unless `suffix` is given, which renames `other`'s copy (`reward` -> `reward_trial`).
        In a level join, columns this table already has once per matched key (a step's `model`,
        which is its trial's) are left as they are, so joining the same parent twice is harmless.
        """
        names = (on,) if isinstance(on, str) else tuple(on)
        if not names:
            raise ValueError("join: `on` needs at least one name")
        if how not in ("left", "inner"):
            raise ValueError(f"join: how={how!r} isn't supported; use 'left' or 'inner'")
        left, right = self.schema, other.schema
        self.schema.require(names, "join (this table)")
        other.schema.require(names, "join (the other table)")
        by_level = all(n in left.levels and n in right.levels for n in names)
        if by_level:
            depth = len(right.levels)
            if left.levels[:depth] != right.levels:
                raise ValueError(
                    f"join: the other table's levels {list(right.levels)} must be a prefix of this "
                    f"table's levels {list(left.levels)} to join on {list(names)}"
                )
            if max(right.levels.index(n) for n in names) != depth - 1:
                raise ValueError(
                    f"join: the other table has several rows per {list(names)}. Join on its "
                    f"deepest level, {right.levels[-1]!r}, so each row matches one."
                )
            grain_depth = depth
        else:
            depth = 0
            # The added columns are constant wherever every `on` value is.
            where = [left.levels.index(n) + 1 if n in left.levels else left.grain.get(n) for n in names]
            grain_depth = None if None in where else max(w for w in where if w is not None)
        if columns is not None:
            other.schema.require(columns, "join columns")
        added = {c: t for c, t in (right.columns or {}).items() if c not in names and (columns is None or c in columns)}
        if columns is not None and right.open:
            added = {c: Any for c in columns if c not in names}
        taken = set(left.levels) | set(left.columns or ())
        if by_level:
            # A column this table already holds once per matched key came from that same parent
            # (a step's `model` is its trial's), so it's skipped rather than reported.
            added = {c: t for c, t in added.items() if not (c in taken and left.constant(c, depth))}
        clash = [c for c in added if c in taken]
        if clash and suffix is None:
            raise ValueError(
                f"join: column(s) {clash} are on both tables. Pass columns=[...] to add only "
                f"some of the other table's columns, or suffix='_x' to keep both copies."
            )
        renamed = {c: c + suffix if suffix is not None and c in clash else c for c in added}
        still = [renamed[c] for c in clash if renamed[c] in taken]
        if still:
            raise ValueError(f"join: column(s) {still} still clash after adding suffix {suffix!r}")
        if left.columns is None or right.columns is None:
            schema_columns = None
        else:
            schema_columns = {**left.columns, **{renamed[c]: t for c, t in added.items()}}
        grain = dict(left.grain)
        if grain_depth is not None:
            for c in added:
                grain[renamed[c]] = min(right.grain.get(c, len(right.levels)), grain_depth) if by_level else grain_depth
        schema = replace(left, columns=schema_columns, grain=grain)
        make = lambda: ops.JoinOp(
            depth,
            on=None if by_level else names,
            inner=how == "inner",
            columns=None if right.open and columns is None else tuple(added),
            suffix=suffix,
        )
        return Table(Node(make, self._node, schema, "join", others=(other._node,)))

    def group_by(self, *names: str) -> GroupedTable:
        return GroupedTable(self, names)

    # --- LM operators -------------------------------------------------------------------

    def lm_map(
        self,
        sig: SigLike,
        *,
        instructions: str | prompts.Prompt | None = None,
        lm=None,
        module: type[dspy.Module] = dspy.Predict,
        on_error: str = "skip",
    ) -> Table:
        """One LM call per row; the signature's outputs become new columns."""
        parsed, records = self._row_inputs(sig, sigs.parse(sig, prompts.text_of(instructions)))
        live = prompts.live(instructions)
        self.schema.require(sigs.inputs(parsed), "lm_map")
        schema = self.schema.with_columns(sigs.outputs(parsed))
        remake = lambda t, ins: t.lm_map(sig, instructions=ins, lm=lm, module=module, on_error=on_error)
        return self._then(
            lambda: ops.LMMapOp(parsed, lm=lm, module=module, on_error=on_error, records=records, prompt=live),
            schema,
            "lm_map",
            _spec("lm_map", parsed, remake, live),
        )

    def lm_filter(
        self,
        sig: SigLike,
        *,
        instructions: str | prompts.Prompt | None = None,
        lm=None,
        module: type[dspy.Module] = dspy.Predict,
        on_error: str = "skip",
    ) -> Table:
        """Keep rows where the signature's single bool output is true."""
        parsed, records = self._row_inputs(sig, sigs.parse(sig, prompts.text_of(instructions)))
        live = prompts.live(instructions)
        sigs.bool_output(parsed)
        self.schema.require(sigs.inputs(parsed), "lm_filter")
        remake = lambda t, ins: t.lm_filter(sig, instructions=ins, lm=lm, module=module, on_error=on_error)
        return self._then(
            lambda: ops.LMFilterOp(parsed, lm=lm, module=module, on_error=on_error, records=records, prompt=live),
            self.schema,
            "lm_filter",
            _spec("lm_filter", parsed, remake, live),
        )

    def lm_extract(
        self,
        sig: SigLike,
        *,
        level: str | None = None,
        keep: tuple[str, ...] = (),
        instructions: str | prompts.Prompt | None = None,
        lm=None,
        module: type[dspy.Module] = dspy.Predict,
        on_error: str = "skip",
    ) -> Table:
        """One row per element of the signature's single list output, one level deeper.

        `"trace -> failures: list[str]"` makes a `failure` level with a `failure` column.
        Elements that are objects become columns. `keep` carries parent columns along.
        """
        parsed, records = self._row_inputs(sig, sigs.parse(sig, prompts.text_of(instructions)))
        live = prompts.live(instructions)
        output = sigs.list_output(parsed)
        self.schema.require([*sigs.inputs(parsed), *keep], "lm_extract")
        level = level or output.rstrip("s")
        known = self.schema.columns or {}
        schema = Schema(
            (*self.schema.levels, level), {**{k: known.get(k, Any) for k in keep}, level: Any}, self._kept_grain(keep)
        )
        return self._then(
            lambda: ops.LMExtractOp(
                parsed, level, list(keep), lm=lm, module=module, on_error=on_error, records=records, prompt=live
            ),
            schema,
            "lm_extract",
            _spec(
                "lm_extract",
                parsed,
                lambda t, ins: t.lm_extract(
                    sig, level=level, keep=keep, instructions=ins, lm=lm, module=module, on_error=on_error
                ),
                live,
            ),
        )

    def _row_inputs(self, sig: SigLike, parsed):
        """Fit a row operator's signature to this table.

        An input named after the row's own level (`step` on a steps table) gets the whole row,
        and an input left untyped in a string signature (`reward`) takes its column's type.
        """
        parsed = sigs.with_column_types(sig, parsed, self.schema.columns or {})
        name = self.schema.row_name
        if name is None or name not in sigs.inputs(parsed):
            return parsed, {}
        return sigs.as_record(parsed, name), {name: self.schema.record}

    # --- Running ------------------------------------------------------------------------

    def events(self, max_concurrency: int | None = None):
        """Async iterator over every output event, provisional rows and closes included.

        `async for event in table.events(): ...`
        """
        return runtime.stream_events(self._node, max_concurrency)

    def collect(self, max_concurrency: int | None = None, lineage: bool = False) -> list[Row]:
        """Run the plan to completion and return the final rows, sorted by key.

        `lineage=True` records what each row was built from, for `row.inputs()`. It keeps
        every intermediate row alive until the result is dropped, so it's off by default.
        """
        return runtime.run([self._node], max_concurrency, lineage)[0]

    async def acollect(self, max_concurrency: int | None = None, lineage: bool = False) -> list[Row]:
        return (await runtime.run_async([self._node], max_concurrency, lineage=lineage))[0]

    def to_pandas(self, max_concurrency: int | None = None):
        return rows_to_pandas(self.collect(max_concurrency))

    def to(self, *sinks, max_concurrency: int | None = None, name: str | None = None) -> list[dict[str, Any]]:
        """Run the plan and write its rows to sinks as they're produced: `table.to(tp.sinks.otlp())`.

        On a live source it runs until interrupted. `name` labels the results (e.g. the OTLP
        sink's evaluation name). Returns per-sink stats; raises `tp.sinks.SinkError` at the end if
        any write failed, after the other sinks have had every row.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ato(*sinks, max_concurrency=max_concurrency, name=name))
        raise RuntimeError("to() can't run inside an event loop (e.g. Jupyter); use `await table.ato(...)`")

    async def ato(self, *sinks, max_concurrency: int | None = None, name: str | None = None) -> list[dict[str, Any]]:
        from .sinks.base import SinkWriter

        if not sinks:
            raise ValueError("to(): pass at least one sink, e.g. tp.sinks.otlp()")
        telemetry.report_sinks(sinks, server=False)
        async with SinkWriter(list(sinks), self.schema, name) as writer:
            async for event in self.events(max_concurrency):
                await writer.send(event)
        writer.raise_errors()
        return writer.stats()

    # --- Tuning -------------------------------------------------------------------------

    def optimize(
        self,
        labels,
        metric,
        *,
        optimizer: str = "gepa",
        budget: int = 60,
        val_frac: float = 0.3,
        seed: int = 0,
        reflection_lm=None,
        max_concurrency: int | None = None,
    ) -> Table:
        """Tune this LM step's instructions against labeled rows, with GEPA.

        `labels` is a DataFrame (or list of dicts) with this table's key column(s), e.g. `trial`,
        plus the right answer. `metric` is an output column to match exactly (a bool, a label,
        a number), or `fn(row, label) -> score` (or `(score, feedback)`) for anything else.
        Returns the same step with the best instructions found; `.instructions` shows them and
        `.optimize_report` compares scores on held-out labels before and after.

        Only this step reruns for each candidate prompt, on the labeled examples GEPA asks
        for; its input rows are read once. `budget` caps how many example runs GEPA makes.
        """
        from .optimize import optimize

        return optimize(
            self,
            labels,
            metric,
            optimizer=optimizer,
            budget=budget,
            val_frac=val_frac,
            seed=seed,
            reflection_lm=reflection_lm,
            max_concurrency=max_concurrency,
        )

    # --- What-if ------------------------------------------------------------------------

    def rerun(self, edit: dict) -> Table:
        """This table as if some rows upstream had been different.

        `edit` maps a row's key to new column values, or to another row's key to make it
        look like that row: `overall.rerun(edit={("trial", "t1"): ("trial", "t2")})` or
        `{("trial", "t1"): {"reward": 1.0}}`. A key is a `(level, id)` pair or a full key.
        Each edit applies at the nearest table upstream (or this one) keyed by that level,
        e.g. the trace summaries rather than the raw trials, and everything above it reruns.
        LM calls whose inputs didn't change come from the cache, so only the work that
        depends on the edit pays; `tp.last_run()` shows how much.

        Editing to another row's key runs the plan up to that table once, to read the row.
        """
        node = self._node
        by_level: dict[str, dict[Key, Any]] = {}
        for key, value in edit.items():
            key = _as_key(key, "edit key")
            by_level.setdefault(key[-1][0], {})[key] = value
        for level, edits in by_level.items():
            target = _nearest(node, level)
            if target is None:
                raise ValueError(f"rerun: no table upstream is keyed by {level!r}")
            copies = {k: _as_key(v, "edit value") for k, v in edits.items() if not isinstance(v, dict)}
            if copies:
                rows = runtime.run([target])[0]
                for key, other in copies.items():
                    match = [r for r in rows if r.key[-len(other) :] == other]
                    if not match:
                        raise ValueError(f"rerun: no row with key {dict(other)} to copy from")
                    edits[key] = dict(match[0].values)
            frozen = {k: dict(v) for k, v in edits.items()}
            edit_node = Node(lambda frozen=frozen: ops.EditOp(frozen), target, target.schema, "edit")
            node = _replace_node(node, target, edit_node)
        return Table(node)


class GroupedTable:
    def __init__(self, table: Table, names: tuple[str, ...]):
        schema = table.schema
        schema.require(names, "group_by")
        levels = [n for n in names if n in schema.levels]
        depth = max((schema.levels.index(n) + 1 for n in levels), default=0)
        self._table = table
        self._names = names
        self._hier = schema.levels[:depth]  # grouping by a level also keys by its ancestors
        self._extra = tuple(n for n in names if n not in schema.levels)
        self._key_names = [*self._hier, *self._extra]
        # Columns with one value per group (a trial's reward when grouping steps by trial)
        # become scalar inputs and are carried onto each output row.
        depth = len(self._hier)
        self._constants = [c for c in schema.grain if schema.constant(c, depth) and c not in self._key_names]

    def _then(self, make, columns: dict[str, Any] | None, label: str, spec: LMSpec | None = None) -> Table:
        child = self._table.schema
        carry = tuple(c for c in self._constants if columns is None or c not in columns)
        if columns is not None:
            columns = {**columns, **{c: (child.columns or {}).get(c, Any) for c in carry}}
        schema = Schema(tuple(self._key_names), columns, {c: child.grain[c] for c in carry})

        def build():
            op = make()
            op.carry = carry
            return op

        return self._table._then(build, schema, label, spec)

    def reduce(
        self, fn: Callable[[list[Row]], dict[str, Any]], columns: dict[str, Any], on_error: str = "raise"
    ) -> Table:
        """Plain Python reduce: `fn(rows) -> dict` per group.

        `columns` declares what `fn` returns, name -> type. It's required: without it, a later
        `join` + `lm_reduce` can't tell these columns hold one value per group, and groups the
        reduce has no row for fail.
        """
        if not isinstance(columns, dict):
            raise TypeError("reduce: `columns` must be a dict of the columns fn returns, e.g. {'n': int}")
        hier, extra = self._hier, self._extra
        return self._then(lambda: ops.PyReduceOp(fn, hier, extra, on_error=on_error), columns, "reduce")

    def _key_inputs(self, names) -> dict[str, Any]:
        """Scalar inputs: group keys and group constants, name -> type."""
        child = self._table.schema
        return {
            n: str if n in child.levels else (child.columns or {}).get(n, str)
            for n in names
            if n in self._key_names or n in self._constants
        }

    def _record(self, names) -> tuple[str, tuple[str, ...] | None] | None:
        """(child level, its columns) when an input names the child level, e.g. `step`."""
        child = self._table.schema
        name = child.row_name
        if name is None or name in self._key_names or name not in names:
            return None
        return name, child.record

    def lm_reduce(
        self,
        sig: SigLike,
        *,
        emit: str | every = "close",
        instructions: str | prompts.Prompt | None = None,
        lm=None,
        module: type[dspy.Module] = dspy.Predict,
        chunk_chars: int | None = None,
        on_error: str = "skip",
    ) -> Table:
        """One LM call per group (a tree of calls for groups too big for one prompt).

        Inputs naming a group key, or a column with one value per group (a trial's reward
        on its steps), get that single value; such columns are also carried onto the output
        rows. Inputs naming child columns get the group's values as one aligned record per
        child. The child level's name (`step`) gets each child's whole row; `rows` gets
        whole records with every column. `group_by()` with no names reduces the whole table.

        `emit="update"` (or `tp.every(n)`) also emits provisional rows on live streams,
        updated as each child (or batch of n) arrives. The final row is the same full
        reduce either way. In batch mode `emit` changes nothing.
        """
        emit_every = _emit_every(emit)
        parsed = sigs.parse(sig, prompts.text_of(instructions))
        live = prompts.live(instructions)
        child = self._table.schema
        key_inputs = self._key_inputs(sigs.inputs(parsed))
        constants = tuple(n for n in key_inputs if n in self._constants)
        child_inputs = [n for n in sigs.inputs(parsed) if n not in key_inputs]
        record = self._record(child_inputs)
        if sigs.ROWS in child_inputs:
            if child_inputs != [sigs.ROWS]:
                raise ValueError("lm_reduce: `rows` already includes every column; don't list columns too")
            child_columns = None
        else:
            child.require(child_inputs, "lm_reduce")
            child_columns = child_inputs
        child_level = child.levels[-1] if child.levels else "row"
        children_name = f"{child_level}s"
        if children_name in sigs.inputs(parsed) or children_name in sigs.outputs(parsed):
            children_name = "items"
        hier, extra = self._hier, self._extra
        chunk = chunk_chars or lm_config.config().reduce_chunk_chars
        return self._then(
            lambda: ops.LMReduceOp(
                parsed,
                key_inputs,
                child_columns,
                children_name,
                hier,
                extra,
                lm=lm,
                module=module,
                chunk_chars=chunk,
                on_error=on_error,
                emit_every=emit_every,
                constants=constants,
                record=record,
                prompt=live,
            ),
            sigs.outputs(parsed),
            "lm_reduce",
            _spec(
                "lm_reduce",
                parsed,
                lambda t, ins: GroupedTable(t, self._names).lm_reduce(
                    sig, emit=emit, instructions=ins, lm=lm, module=module, chunk_chars=chunk_chars, on_error=on_error
                ),
                live,
            ),
        )

    def lm_fold(
        self,
        sig: str,
        *,
        init: dict[str, Any] | None = None,
        emit: str | every = "close",
        instructions: str | prompts.Prompt | None = None,
        lm=None,
        module: type[dspy.Module] = dspy.Predict,
        on_error: str = "skip",
    ) -> Table:
        """Carry state through each group's children, one LM call per child, in key order.

        Fields on both sides of the arrow are state: `"progress, step -> progress, stuck: bool"`
        reads the previous `progress` and the newest child's `step`, and writes the new
        `progress` (plus `stuck`). The output row holds the state after the last child.

        `init` sets initial state (default: "", [], 0 or False by type). `emit="update"`
        or `tp.every(n)` also emits the state so far on live streams. Children arriving
        out of order are handled by recomputing from the earliest one affected.
        """
        emit_every = _emit_every(emit)
        spec = sigs.parse_fold(sig, prompts.text_of(instructions))
        live = prompts.live(instructions)
        child = self._table.schema
        key_inputs = self._key_inputs(n for n in spec.inputs if n not in spec.state)
        constants = tuple(n for n in key_inputs if n in self._constants)
        child_names = [n for n in spec.inputs if n not in spec.state and n not in key_inputs]
        child.require(child_names, "lm_fold")
        known = child.columns or {}
        record = self._record(child_names)
        child_inputs = {
            n: dict if record and n == record[0] else known.get(n, str) if n not in child.levels else str
            for n in child_names
        }
        init = dict(init or {})
        unknown = set(init) - set(spec.state)
        if unknown:
            raise ValueError(f"lm_fold: init has non-state field(s) {sorted(unknown)}; state is {spec.state}")
        init = {name: init.get(name, sigs.default_value(spec.outputs[name])) for name in spec.state}
        child_name = child.levels[-1] if child.levels else "row"
        hier, extra = self._hier, self._extra
        return self._then(
            lambda: ops.FoldOp(
                spec,
                init,
                key_inputs,
                child_inputs,
                child_name,
                hier,
                extra,
                lm=lm,
                module=module,
                on_error=on_error,
                emit_every=emit_every,
                constants=constants,
                record=record,
                prompt=live,
            ),
            dict(spec.outputs),
            "lm_fold",
            LMSpec(
                "lm_fold",
                prompts.text_of(instructions) or "",
                tuple(spec.outputs),
                lambda t, ins: GroupedTable(t, self._names).lm_fold(
                    sig, init=init, emit=emit, instructions=ins, lm=lm, module=module, on_error=on_error
                ),
                live,
            ),
        )


class every:
    """Emit provisional results every `n` children: `emit=tp.every(5)`."""

    def __init__(self, n: int | str):
        if isinstance(n, str):
            raise NotImplementedError("time-based every('30s') isn't supported yet; pass a number of children")
        if n < 1:
            raise ValueError("every(n) needs n >= 1")
        self.n = n

    def __repr__(self) -> str:
        return f"every({self.n})"


def _emit_every(emit: str | every) -> int | None:
    if emit == "close":
        return None
    if emit == "update":
        return 1
    if isinstance(emit, every):
        return emit.n
    raise ValueError(f"emit must be 'close', 'update' or tp.every(n), not {emit!r}")


def collect(*tables: Table, max_concurrency: int | None = None, lineage: bool = False) -> list[list[Row]]:
    """Run several tables in one pass; shared upstream work runs once."""
    return runtime.run([t._node for t in tables], max_concurrency, lineage)


async def acollect(*tables: Table, max_concurrency: int | None = None, lineage: bool = False) -> list[list[Row]]:
    """`collect` for code already inside an event loop, e.g. Jupyter: `await tp.acollect(a, b)`."""
    return await runtime.run_async([t._node for t in tables], max_concurrency, lineage=lineage)


def to(outputs: dict[Table, Any], max_concurrency: int | None = None) -> list[list[dict[str, Any]]]:
    """Run several tables in one pass, each writing to its own sinks; shared upstream work runs once.

        tp.to({verdicts: tp.sinks.otlp(name="judge"), outcomes: [tp.sinks.otlp(name="outcome"), mine]})

    The `collect` of sinks: two outputs built on one `lm_fold` make its LM calls once, not once
    per output. Each value is a sink or a list of sinks. Returns per-sink stats for each output,
    in order; raises `tp.sinks.SinkError` at the end if any write failed.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(ato(outputs, max_concurrency))
    raise RuntimeError("tp.to() can't run inside an event loop (e.g. Jupyter); use `await tp.ato(...)`")


async def ato(outputs: dict[Table, Any], max_concurrency: int | None = None) -> list[list[dict[str, Any]]]:
    """`tp.to` for code already inside an event loop."""
    from .sinks.base import Sink, SinkWriter

    if not outputs:
        raise ValueError("tp.to(): pass {table: sink, ...}")
    writers = []
    for table, sinks in outputs.items():
        sinks = [sinks] if isinstance(sinks, Sink) else list(sinks)
        if not sinks:
            raise ValueError("tp.to(): every table needs at least one sink")
        writers.append(SinkWriter(sinks, table.schema))
    telemetry.report_sinks([s.sink for w in writers for s in w.states], server=False)
    await runtime.run_async([t._node for t in outputs], max_concurrency, [_Writing(w) for w in writers])
    for writer in writers:
        writer.raise_errors()
    return [writer.stats() for writer in writers]


class _Writing:
    """A run's output that goes to a `SinkWriter`, for `tp.to`."""

    def __init__(self, writer) -> None:
        self.writer = writer

    async def consume(self, queue: asyncio.Queue) -> None:
        async with self.writer:
            while (event := await queue.get()) is not ops.END:
                await self.writer.send(event)

    def result(self) -> None:
        return None


def _spec(
    op: str, parsed: type[dspy.Signature], remake: Callable[[Table, str], Table], prompt: prompts.Prompt | None = None
) -> LMSpec:
    return LMSpec(op, parsed.instructions, tuple(sigs.outputs(parsed)), remake, prompt)


def _as_key(key: Any, what: str) -> Key:
    """`("trial", "t1")` or a full key `(("task", "a"), ("trial", "t1"))`, as a full key."""
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str):
        return (key,)
    if isinstance(key, tuple) and key and all(isinstance(p, tuple) and len(p) == 2 for p in key):
        return key
    raise ValueError(f"rerun: {what} {key!r} should be a (level, id) pair or a tuple of them")


def _nearest(node: Node, level: str) -> Node | None:
    """The closest node at or above `node` whose rows are keyed down to `level`."""
    frontier, seen = [node], set()
    while frontier:
        nxt = []
        for n in frontier:
            if id(n) in seen:
                continue
            seen.add(id(n))
            if n.schema.levels and n.schema.levels[-1] == level:
                return n
            nxt += [p for p in (n.parent, *n.others) if p is not None]
        frontier = nxt
    return None


def _replace_node(node: Node, old: Node, new: Node, memo: dict | None = None) -> Node:
    """A copy of the plan above `node` with `old` swapped for `new`; untouched parts are shared."""
    memo = {} if memo is None else memo
    if node is old:
        return new
    if id(node) in memo:
        return memo[id(node)]
    parent = _replace_node(node.parent, old, new, memo) if node.parent is not None else None
    others = tuple(_replace_node(o, old, new, memo) for o in node.others)
    out = (
        node
        if parent is node.parent and all(a is b for a, b in zip(others, node.others))
        else replace(node, parent=parent, others=others)
    )
    memo[id(node)] = out
    return out


def rows_to_pandas(rows: list[Row]):
    import pandas as pd

    return pd.DataFrame([row.to_dict() for row in rows])
