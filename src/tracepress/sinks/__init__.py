"""Sinks: where a pipeline's rows go. `table.to(tp.sinks.otlp())`, or
`client.register(name, pipeline, sinks=[tp.sinks.otlp()])` to keep a server writing them."""

from .base import Sink, SinkError, SinkWriter
from .otlp import OTLPSink, otlp

__all__ = ["OTLPSink", "Sink", "SinkError", "SinkWriter", "otlp"]
