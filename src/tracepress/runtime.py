"""Runs a plan DAG: one asyncio task per operator, connected by queues.

Batch and streaming share this runtime. A bounded source simply ends.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import TYPE_CHECKING

from . import telemetry
from .lm import Executor, RunStats
from .operators import END, JoinOp, Operator, supersedes
from .rows import Event, Row, RowAdded, RowUpdated, sort_key

if TYPE_CHECKING:
    from .plan import Node

last_run: RunStats | None = None


class SourceOp(Operator):
    def __init__(self, source, table: str):
        super().__init__()
        self.source, self.table = source, table

    async def produce(self) -> None:
        async for event in self.source.events(self.table):
            if self.lineage and isinstance(event, (RowAdded, RowUpdated)) and event.row._sources is None:
                event = type(event)(replace(event.row, _sources=()))  # a source row: lineage starts here
            self.emit(event)
        self.emit(END)


class Collector:
    """Keeps the newest final version of each row."""

    def __init__(self) -> None:
        self.rows: dict = {}

    async def consume(self, queue: asyncio.Queue) -> None:
        while (event := await queue.get()) is not END:
            if (
                isinstance(event, (RowAdded, RowUpdated))
                and event.row.final
                and supersedes(event.row, self.rows.get(event.row.key))
            ):
                self.rows[event.row.key] = event.row

    def result(self) -> list[Row]:
        return sorted(self.rows.values(), key=lambda r: sort_key(r.key))


class EventQueue:
    """Passes every event through, for `Table.events()`."""

    def __init__(self) -> None:
        self.out: asyncio.Queue = asyncio.Queue()

    async def consume(self, queue: asyncio.Queue) -> None:
        while True:
            event = await queue.get()
            self.out.put_nowait(event)
            if event is END:
                return

    def result(self) -> None:
        return None


async def run_async(
    nodes: list[Node], max_concurrency: int | None = None, sinks: list | None = None, lineage: bool = False
) -> list:
    global last_run
    executor = Executor(max_concurrency)
    ops: dict[int, Operator] = {}
    coros = []

    def build(node: Node) -> tuple[Operator, bool]:
        """Returns the operator and whether any source upstream of it is live."""
        if id(node) in ops:
            op = ops[id(node)]
            return op, op.live
        op = node.make()
        op.executor = executor
        op.lineage = lineage
        op.label = node.label
        ops[id(node)] = op
        if node.parent is None:
            assert isinstance(op, SourceOp)
            op.live = not op.source.bounded
            coros.append(op.produce())
        else:
            queue: asyncio.Queue = asyncio.Queue()
            parent, live = build(node.parent)
            parent.outputs.append(queue)
            coros.append(op.consume(queue))
            for other in node.others:  # a second input, e.g. the right side of a join
                assert isinstance(op, JoinOp)
                side: asyncio.Queue = asyncio.Queue()
                other_op, other_live = build(other)
                other_op.outputs.append(side)
                live = live or other_live
                coros.append(op.consume_right(side))
            op.live = live
        return op, op.live

    sinks = sinks or [Collector() for _ in nodes]
    for node, sink in zip(nodes, sinks):
        queue: asyncio.Queue = asyncio.Queue()
        build(node)[0].outputs.append(queue)
        coros.append(sink.consume(queue))

    last_run = executor.stats  # already, so a live run's progress can be read
    report = telemetry.RunReport(executor.stats, nodes, ops, lineage)
    tasks = [asyncio.ensure_future(c) for c in coros]
    beat = asyncio.ensure_future(report.heartbeat())  # usage of a long or live run, as it happens
    # Operators fail this to stop the run at once, e.g. on an error every call will hit.
    executor.stop = stop = asyncio.get_running_loop().create_future()
    work = asyncio.gather(*tasks)  # fails with the first task that fails
    work.add_done_callback(lambda f: f.cancelled() or f.exception())  # read, so a stopped run doesn't warn
    error: BaseException | None = None
    try:
        done, _ = await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
        failures = [e for f in done if (e := f.exception())]
        if failures:
            raise failures[0]
    except BaseException as e:
        error = e
        raise
    finally:
        # A run that ended early must not leave LM calls running, in a loop that may live on.
        spawned = [task for op in ops.values() for task in op.cancel()]
        for task in [*tasks, stop, beat]:
            task.cancel()
        executor.stats.conclude(error)
        last_run = executor.stats
        report.completed(error)
        await asyncio.gather(*tasks, *spawned, beat, return_exceptions=True)  # sources release what they hold
    return [sink.result() for sink in sinks]


async def stream_events(node: Node, max_concurrency: int | None = None) -> AsyncIterator[Event]:
    sink = EventQueue()
    run = asyncio.ensure_future(run_async([node], max_concurrency, [sink]))
    run.add_done_callback(lambda _: sink.out.put_nowait(END))  # a failed run never sends its own
    try:
        while (event := await sink.out.get()) is not END:
            yield event
        await run
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)


def run_sync(coro, name: str, async_hint: str):
    """Run `coro` on a fresh event loop, or raise a helpful error if a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(f"{name}() can't run inside an event loop (e.g. Jupyter); use `{async_hint}`")


def run(nodes: list[Node], max_concurrency: int | None = None, lineage: bool = False) -> list[list[Row]]:
    return run_sync(run_async(nodes, max_concurrency, lineage=lineage), "collect", "await table.acollect()")
