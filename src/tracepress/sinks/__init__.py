"""Sinks: where a pipeline's rows go. `table.to(tp.sinks.grafana(...))`,
`tp.sinks.datadog(...)`, `tp.sinks.langfuse(...)`, `tp.sinks.otlp(...)`, or
`client.register(name, pipeline, sinks=[...])` to keep a server writing them."""

from .base import Sink, SinkError, SinkWriter
from .otlp import OTLPSink, datadog, grafana, langfuse, otlp

__all__ = ["OTLPSink", "Sink", "SinkError", "SinkWriter", "datadog", "grafana", "langfuse", "otlp"]
