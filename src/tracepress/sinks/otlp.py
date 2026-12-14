"""Send results to any OpenTelemetry backend: `tp.sinks.otlp("http://localhost:4318")`.

Each row becomes a span (and a log record) that follows the GenAI evaluation conventions:
`gen_ai.evaluation.name`, plus `gen_ai.evaluation.score.value`, `.score.label` and
`.explanation` from the columns you name. Every other column rides along as `tracepress.<column>`.

When a row comes from OpenTelemetry traces, its span joins the agent's own trace (the same trace
id, under the step's span when there is one), so Grafana Tempo, Langfuse or Phoenix show the
result inside the trace it's about. Rows from other sources get a stable trace id of their own,
one per trace, trial, trajectory or session.

With `updates=True`, rows still being computed (a live `lm_fold` with `emit="update"`, say)
go out too, as log records only: spans can't change once sent, so a row's span waits for its
final version. Every record says which it is in `tracepress.row.final` and `tracepress.row.version`.

Requests are OTLP/HTTP JSON, so this works with Grafana Alloy, the OpenTelemetry Collector,
Grafana Cloud, Langfuse, Phoenix, Datadog, Honeycomb and anything else that takes OTLP/HTTP.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import time
import urllib.parse
from collections.abc import Iterable
from typing import Any

from ..rows import Row, json_safe
from ..schema import Schema
from .base import Sink

HEX32 = re.compile(r"^[0-9a-f]{32}$")
HEX16 = re.compile(r"^[0-9a-f]{16}$")
TRACE_LEVELS = ("trace", "trial", "trajectory", "session")  # a row's "trace" in each source
SIGNALS = ("traces", "logs")


def _version() -> str:
    from .. import __version__

    return __version__


def _env_headers(raw: str | None) -> dict[str, str]:
    """`OTEL_EXPORTER_OTLP_HEADERS`: `key=value,key2=value2`, values URL-encoded."""
    headers = {}
    for pair in (raw or "").split(","):
        if "=" in pair:
            key, value = pair.split("=", 1)
            headers[key.strip()] = urllib.parse.unquote(value.strip())
    return headers


def _value(value: Any, limit: int) -> dict[str, Any]:
    """A column value as an OTLP AnyValue. Lists and dicts become JSON text."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return {"stringValue": text}


def _attrs(pairs: Iterable[tuple[str, Any]], limit: int) -> list[dict[str, Any]]:
    return [{"key": k, "value": _value(v, limit)} for k, v in pairs if v is not None]


def _hash(*parts: Any, size: int) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:size]


class OTLPSink(Sink):
    """Rows as OTLP spans and log records. See the module docstring; build with `tp.sinks.otlp`."""

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        headers: dict[str, str] | None = None,
        name: str | None = None,
        score: str | None = None,
        label: str | None = None,
        explanation: str | None = None,
        signals: Iterable[str] = SIGNALS,
        updates: bool = False,
        service_name: str = "tracepress",
        max_chars: int = 8192,
        timeout: float = 10.0,
        retries: int = 3,
        _kind: str = "otlp",
    ):
        endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://localhost:4318"
        self.endpoint = endpoint.rstrip("/").removesuffix("/v1/traces").removesuffix("/v1/logs")
        self.headers = {**_env_headers(os.environ.get("OTEL_EXPORTER_OTLP_HEADERS")), **(headers or {})}
        self.signals = tuple(signals)
        unknown = set(self.signals) - set(SIGNALS)
        if unknown or not self.signals:
            raise ValueError(f"otlp sink: signals must be some of {SIGNALS}, got {self.signals}")
        if updates and "logs" not in self.signals:
            raise ValueError("otlp sink: updates=True sends rows in progress as logs, so signals must include 'logs'")
        self.finals_only = not updates
        self.name, self.score, self.label, self.explanation = name, score, label, explanation
        self.service_name, self.max_chars = service_name, max_chars
        self.timeout, self.retries = timeout, retries
        self._kind = _kind
        self._session = None
        self._eval_name = name or "tracepress"

    @property
    def kind(self) -> str:
        return self._kind

    def __getstate__(self):  # shipped to a server by `register`: never an open session
        return {**self.__dict__, "_session": None}

    async def open(self, schema: Schema, pipeline: str | None) -> None:
        import aiohttp

        named = [c for c in (self.score, self.label, self.explanation) if c]
        schema.require(named, "otlp sink")
        self._eval_name = self.name or pipeline or "tracepress"
        self._session = aiohttp.ClientSession(
            headers={"Content-Type": "application/json", **self.headers},
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        )

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def write(self, rows: list[Row]) -> None:
        now = str(time.time_ns())
        records = [self.record(row) for row in rows]
        resource = {"attributes": _attrs([("service.name", self.service_name)], self.max_chars)}
        scope = {"name": "tracepress", "version": _version()}
        finals = [r for row, r in zip(rows, records) if row.final]  # a span can't be updated once sent
        if "traces" in self.signals and finals:
            spans = [self._span(r, now) for r in finals]
            body = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": scope, "spans": spans}]}]}
            await self._post("/v1/traces", body)
        if "logs" in self.signals:
            logs = [self._log(r, now) for r in records]
            body = {"resourceLogs": [{"resource": resource, "scopeLogs": [{"scope": scope, "logRecords": logs}]}]}
            await self._post("/v1/logs", body)

    # --- One row ------------------------------------------------------------------------

    def record(self, row: Row) -> dict[str, Any]:
        """What a row exports as: its ids and attributes, shared by its span and its log record."""
        values = json_safe(row.values)
        trace_id, parent = self._ids(row)
        attrs: list[tuple[str, Any]] = [("gen_ai.evaluation.name", self._eval_name)]
        evaluation: list[tuple[str, Any]] = []
        if self.score:
            score = values.get(self.score)
            if isinstance(score, (bool, int, float)):
                evaluation.append(("gen_ai.evaluation.score.value", float(score)))
        if self.label and values.get(self.label) is not None:
            evaluation.append(("gen_ai.evaluation.score.label", str(values[self.label])))
        if self.explanation and values.get(self.explanation) is not None:
            evaluation.append(("gen_ai.evaluation.explanation", str(values[self.explanation])))
        attrs += evaluation
        attrs += [(f"tracepress.key.{level}", ident) for level, ident in row.key]
        attrs += [(f"tracepress.{name}", value) for name, value in values.items()]
        attrs += [("tracepress.row.final", row.final), ("tracepress.row.version", row.version)]
        return {
            "trace_id": trace_id,
            "span_id": _hash(self._eval_name, row.key, size=16),
            "parent": parent,
            "attrs": attrs,
            "evaluation": [("gen_ai.evaluation.name", self._eval_name), *evaluation],
            "body": {**{level: ident for level, ident in row.key}, **values},
        }

    def _ids(self, row: Row) -> tuple[str, str | None]:
        """The row's trace id, and the span to hang its span under (when it came from OTel)."""
        traced = str(row.get("trace", "") or row.get("trace_id", "")).lower()
        if HEX32.match(traced):
            parent = str(row.get("span_id", "") or "").lower()
            return traced, parent if HEX16.match(parent) else None
        # Not from OTel: one stable trace per trace, trial, trajectory or session.
        prefix = row.key
        for i, (level, _) in enumerate(row.key):
            if level in TRACE_LEVELS:
                prefix = row.key[: i + 1]
                break
        return _hash(prefix, size=32), None

    def _span(self, record: dict[str, Any], now: str) -> dict[str, Any]:
        span = {
            "traceId": record["trace_id"],
            "spanId": record["span_id"],
            "name": f"evaluate {self._eval_name}",
            "kind": 1,
            "startTimeUnixNano": now,
            "endTimeUnixNano": now,
            "attributes": _attrs(record["attrs"], self.max_chars),
            "status": {"code": 1},
        }
        if record["parent"]:
            span["parentSpanId"] = record["parent"]
        if len(record["evaluation"]) > 1:  # the result as the conventions' event, for backends that read it
            span["events"] = [
                {
                    "timeUnixNano": now,
                    "name": "gen_ai.evaluation.result",
                    "attributes": _attrs(record["evaluation"], self.max_chars),
                }
            ]
        return span

    def _log(self, record: dict[str, Any], now: str) -> dict[str, Any]:
        return {
            "timeUnixNano": now,
            "observedTimeUnixNano": now,
            "severityNumber": 9,
            "severityText": "INFO",
            "eventName": "gen_ai.evaluation.result",
            "body": {"stringValue": json.dumps(record["body"], default=str)},
            "attributes": _attrs(record["attrs"], self.max_chars),
            "traceId": record["trace_id"],
            "spanId": record["span_id"],
        }

    async def _post(self, path: str, body: dict[str, Any]) -> None:
        import aiohttp

        if self._session is None:
            raise RuntimeError("otlp sink: write() before open()")
        url, data = self.endpoint + path, json.dumps(body)
        for attempt in range(self.retries + 1):
            try:
                async with self._session.post(url, data=data) as resp:
                    if resp.status < 300:
                        return
                    text = (await resp.text())[:300]
                    if resp.status not in (408, 429) and resp.status < 500:
                        raise ValueError(f"{url} said {resp.status}: {text}")  # retrying won't help
                    problem: Exception = RuntimeError(f"{url} said {resp.status}: {text}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                problem = e
            if attempt < self.retries:
                await asyncio.sleep(0.5 * 2**attempt)
        raise problem


def otlp(
    endpoint: str | None = None,
    *,
    headers: dict[str, str] | None = None,
    name: str | None = None,
    score: str | None = None,
    label: str | None = None,
    explanation: str | None = None,
    signals: Iterable[str] = SIGNALS,
    updates: bool = False,
    service_name: str = "tracepress",
    max_chars: int = 8192,
    timeout: float = 10.0,
    retries: int = 3,
) -> OTLPSink:
    """A sink that sends rows to an OTLP/HTTP endpoint as evaluation spans and log records.

    - `endpoint`: the collector's base URL, default `OTEL_EXPORTER_OTLP_ENDPOINT` or
      `http://localhost:4318`. `/v1/traces` and `/v1/logs` are added.
    - `headers`: e.g. auth for Grafana Cloud or Langfuse, merged over `OTEL_EXPORTER_OTLP_HEADERS`.
    - `name`: the evaluation's name; defaults to the registered pipeline's name, or "tracepress".
    - `score`, `label`, `explanation`: the columns that hold the result's number, its category
      and why, exported under the GenAI evaluation conventions. All optional.
    - `signals`: `("traces", "logs")` by default; pass one to send only that.
    - `updates`: also send rows still in progress (e.g. `lm_fold(..., emit="update")` on a
      live source), as log records; each row's span is sent once, with its final version.
    """
    return OTLPSink(
        endpoint,
        headers=headers,
        name=name,
        score=score,
        label=label,
        explanation=explanation,
        signals=signals,
        updates=updates,
        service_name=service_name,
        max_chars=max_chars,
        timeout=timeout,
        retries=retries,
    )


def _basic_auth(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def grafana(
    endpoint: str | None = None,
    *,
    api_key: str | None = None,
    instance_id: str | int | None = None,
    headers: dict[str, str] | None = None,
    name: str | None = None,
    score: str | None = None,
    label: str | None = None,
    explanation: str | None = None,
    signals: Iterable[str] = SIGNALS,
    updates: bool = False,
    service_name: str = "tracepress",
    max_chars: int = 8192,
    timeout: float = 10.0,
    retries: int = 3,
) -> OTLPSink:
    """Send results to Grafana Cloud or a local Grafana / Alloy collector over OTLP/HTTP.

    - `endpoint`: Grafana Cloud OTLP gateway URL (e.g.
      `"https://otlp-gateway-prod-us-central-0.grafana.net/otlp"`), or a local collector.
      Defaults to `GRAFANA_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT`, or `http://localhost:4318`.
    - `instance_id` and `api_key`: Grafana Cloud OTLP instance ID and access policy token
      (defaults to `GRAFANA_INSTANCE_ID` and `GRAFANA_API_KEY`). You can also pass
      `api_key="instance_id:token"`. Leave both unset for an unauthenticated local collector.
    """
    url = (
        endpoint
        or os.environ.get("GRAFANA_OTLP_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        or "http://localhost:4318"
    )
    key = api_key if api_key is not None else os.environ.get("GRAFANA_API_KEY")
    inst = instance_id if instance_id is not None else os.environ.get("GRAFANA_INSTANCE_ID")
    auth: dict[str, str] = {}
    if key:
        if inst is not None and str(inst):
            auth["Authorization"] = _basic_auth(str(inst), key)
        elif ":" in key:
            user, pwd = key.split(":", 1)
            auth["Authorization"] = _basic_auth(user, pwd)
        elif "grafana.net" in url:
            raise ValueError(
                "grafana sink: Grafana Cloud requires instance_id (or GRAFANA_INSTANCE_ID) alongside api_key"
            )
        else:
            auth["Authorization"] = f"Bearer {key}"
    return OTLPSink(
        url,
        headers={**auth, **(headers or {})},
        name=name,
        score=score,
        label=label,
        explanation=explanation,
        signals=signals,
        updates=updates,
        service_name=service_name,
        max_chars=max_chars,
        timeout=timeout,
        retries=retries,
        _kind="grafana",
    )


def datadog(
    endpoint: str | None = None,
    *,
    api_key: str | None = None,
    site: str | None = None,
    headers: dict[str, str] | None = None,
    name: str | None = None,
    score: str | None = None,
    label: str | None = None,
    explanation: str | None = None,
    signals: Iterable[str] = SIGNALS,
    updates: bool = False,
    service_name: str = "tracepress",
    max_chars: int = 8192,
    timeout: float = 10.0,
    retries: int = 3,
) -> OTLPSink:
    """Send results to Datadog over OTLP/HTTP (agentless intake or local Datadog Agent).

    - `endpoint`: explicit OTLP base URL (e.g. `"https://otlp.datadoghq.eu"` or
      `"http://localhost:4318"` for a local Datadog Agent). Defaults to `DD_OTLP_ENDPOINT` or
      `https://otlp.<site>`.
    - `api_key`: Datadog API key (defaults to `DD_API_KEY`). Required for Datadog cloud intake;
      optional when pointing `endpoint` at a local Datadog Agent.
    - `site`: Datadog site such as `"datadoghq.com"`, `"datadoghq.eu"`, `"us3.datadoghq.com"`,
      or `"us5.datadoghq.com"` (defaults to `DD_SITE` or `"datadoghq.com"`).
    """
    dd_site = (site or os.environ.get("DD_SITE") or "datadoghq.com").removeprefix("https://").removeprefix("http://")
    dd_site = dd_site.strip("/")
    url = endpoint or os.environ.get("DD_OTLP_ENDPOINT") or f"https://otlp.{dd_site}"
    key = api_key if api_key is not None else os.environ.get("DD_API_KEY")
    if not key and ("datadoghq." in url or "ddog-gov." in url):
        raise ValueError("datadog sink: pass api_key=... or set DD_API_KEY")
    auth: dict[str, str] = {"dd-api-key": key, "compute_stats": "true"} if key else {}
    return OTLPSink(
        url,
        headers={**auth, **(headers or {})},
        name=name,
        score=score,
        label=label,
        explanation=explanation,
        signals=signals,
        updates=updates,
        service_name=service_name,
        max_chars=max_chars,
        timeout=timeout,
        retries=retries,
        _kind="datadog",
    )


def langfuse(
    endpoint: str | None = None,
    *,
    public_key: str | None = None,
    secret_key: str | None = None,
    headers: dict[str, str] | None = None,
    name: str | None = None,
    score: str | None = None,
    label: str | None = None,
    explanation: str | None = None,
    signals: Iterable[str] = ("traces",),
    updates: bool = False,
    service_name: str = "tracepress",
    max_chars: int = 8192,
    timeout: float = 10.0,
    retries: int = 3,
) -> OTLPSink:
    """Send results to Langfuse over OTLP/HTTP (traces only by default).

    - `endpoint`: Langfuse base URL (e.g. `"https://cloud.langfuse.com"`,
      `"https://us.cloud.langfuse.com"`, or `"http://localhost:3000"`). `/api/public/otel` is
      appended automatically when omitted. Defaults to `LANGFUSE_BASE_URL`, `LANGFUSE_HOST`,
      or `"https://cloud.langfuse.com"`.
    - `public_key` and `secret_key`: Langfuse project keys (`pk-lf-...`, `sk-lf-...`),
      defaulting to `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.
    """
    base = (
        endpoint
        or os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    )
    base = base.rstrip("/").removesuffix("/v1/traces").removesuffix("/v1/logs")
    if not base.endswith("/api/public/otel"):
        base = f"{base}/api/public/otel"
    pk = public_key if public_key is not None else os.environ.get("LANGFUSE_PUBLIC_KEY")
    sk = secret_key if secret_key is not None else os.environ.get("LANGFUSE_SECRET_KEY")
    if not pk or not sk:
        raise ValueError(
            "langfuse sink: pass public_key=... and secret_key=... or set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
        )
    auth = {"Authorization": _basic_auth(pk, sk)}
    return OTLPSink(
        base,
        headers={**auth, **(headers or {})},
        name=name,
        score=score,
        label=label,
        explanation=explanation,
        signals=signals,
        updates=updates,
        service_name=service_name,
        max_chars=max_chars,
        timeout=timeout,
        retries=retries,
        _kind="langfuse",
    )
