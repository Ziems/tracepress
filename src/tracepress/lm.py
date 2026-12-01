"""The shared LM executor: model config, concurrency limits, usage accounting.

Caching comes from DSPy's own request cache (on disk by default), which keys on the
model, the rendered prompt and the call settings. Re-running a pipeline therefore only
pays for calls whose inputs changed.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import dspy
from dspy.utils.exceptions import AdapterParseError
from dspy.utils.usage_tracker import track_usage

log = logging.getLogger("tracepress")

# The model the examples and docs suggest. There is no default: the user always picks one.
SUGGESTED_LM = "openrouter:openai/gpt-6-luna"

PORTKEY_BASE_URL = "https://api.portkey.ai/v1"

# USD per million (input, output) tokens, for models DSPy's price table doesn't cover.
# Extend with `tp.configure(prices={...})`, keyed by the model name (`lm.model`).
PRICES = {
    "openrouter/openai/gpt-6-luna": (0.10, 0.50),
    # typesafe.ai lists $42 per billion input tokens; it lists no output price, so this assumes
    # the same. Jev's outputs are a few tokens per decision, so the assumption barely matters.
    "typesafe:jev-latest": (0.042, 0.042),
}


@dataclass
class Config:
    # A `provider:model` string (see `resolve_lm`), a plain DSPy model string, or a
    # dspy.LM. None means "read TRACEPRESS_LM", and fail if that isn't set either.
    lm: str | dspy.LM | None = None
    # How prompts and structured outputs are formatted. JSON parses more reliably than
    # DSPy's default text markers with the models we use.
    adapter: dspy.Adapter = field(default_factory=dspy.JSONAdapter)
    # Tried in order when a response can't be parsed. A different format is also a
    # different cache entry, so a cached bad response can't fail the same call forever.
    fallback_adapters: list[dspy.Adapter] = field(default_factory=lambda: [dspy.XMLAdapter()])
    max_concurrency: int = 128
    # Seconds before a call is abandoned and retried. Requests occasionally hang (litellm
    # would wait 10 minutes), and one hang stalls a whole fold. Measured on GPT-6 Luna:
    # per-row and fold-step calls p50 ~4s, worst ~15s; reduces scale with their output.
    # Enforced here rather than passed to the LM, so changing it keeps the cache valid.
    request_timeout: float = 30.0  # lm_map / lm_filter / lm_extract / fold steps / running updates
    reduce_timeout: float = 120.0  # full reduce and merge calls, whose prompts can be large
    timeout_retries: int = 2
    # Rendered size budget for one reduce call before it is split into a tree reduce.
    reduce_chunk_chars: int = 120_000
    prices: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(PRICES))
    # Anonymous usage telemetry, one event per run (see telemetry.py). Also off with
    # TRACEPRESS_TELEMETRY=0 or DO_NOT_TRACK=1.
    telemetry: bool = True


_config = Config()


def configure(**kwargs: Any) -> Config:
    """Set global defaults, e.g. `tp.configure(lm="openrouter:openai/gpt-6-luna", max_concurrency=256)`."""
    for name, value in kwargs.items():
        if not hasattr(_config, name):
            raise TypeError(f"unknown setting {name!r}")
        if name == "prices":
            value = {**_config.prices, **value}  # added to the prices so far (built-ins included), not a new table
        setattr(_config, name, value)
    return _config


def config() -> Config:
    return _config


_env_loaded = False


def _load_env() -> None:
    """Read `.env` in the working directory once. Variables already set win."""
    global _env_loaded
    if _env_loaded:
        return
    _env_loaded = True
    env = Path.cwd() / ".env"
    if env.exists():
        from dotenv import load_dotenv

        load_dotenv(env)


def _require_env(name: str, spec: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{spec!r} needs {name}; set it in the environment or in .env")
    return value


Route = tuple[str, dict[str, Any], tuple[str, str]]  # (DSPy model string, LM options, (gateway, model) label)


def _openrouter(model: str, spec: str) -> Route:
    _require_env("OPENROUTER_API_KEY", spec)
    # For models with no known price (e.g. ones newer than DSPy's price table), ask
    # OpenRouter to report each call's cost. Only for those: the flag changes the request,
    # so adding it to priced models would miss every response already cached for them.
    priced = call_cost(f"openrouter/{model}", 1, 1)
    kwargs: dict[str, Any] = {} if priced else {"extra_body": {"usage": {"include": True}}}
    return f"openrouter/{model}", kwargs, ("openrouter", model)


def _portkey(model: str, spec: str) -> Route:
    # Portkey's Model Catalog addresses models as `@<provider slug>/<model>`, sent to its
    # OpenAI-compatible gateway with the Portkey key. `portkey:openai-prod/gpt-5` and
    # `portkey:@openai-prod/gpt-5` are the same model.
    if "/" not in model:
        raise ValueError(f"{spec!r}: Portkey models look like 'portkey:<provider slug>/<model>'")
    slug_model = model if model.startswith("@") else f"@{model}"
    key = _require_env("PORTKEY_API_KEY", spec)
    kwargs = {
        "api_base": os.environ.get("PORTKEY_BASE_URL", PORTKEY_BASE_URL),
        "api_key": key,
        "extra_headers": {"x-portkey-api-key": key},
    }
    return f"openai/{slug_model}", kwargs, ("portkey", slug_model.split("/", 1)[1])  # the slug can name an org


def _typesafe(model: str, spec: str) -> Route:
    # TypeSafe's System One models (Jev) answer decision outputs (Noul, Score, Choice) with
    # probabilities instead of generating text. DSPy routes `typesafe:` models natively.
    _require_env("TYPESAFE_API_KEY", spec)
    return f"typesafe:{model}", {}, ("typesafe", model)


PROVIDERS = {"openrouter": _openrouter, "portkey": _portkey, "typesafe": _typesafe}


def _route(spec: str) -> Route:
    prefix, sep, model = spec.partition(":")
    if sep and "/" not in prefix:
        if prefix not in PROVIDERS:
            raise ValueError(
                f"unknown LM provider {prefix!r} in {spec!r}; known: {', '.join(PROVIDERS)}. "
                "Model strings without a 'provider:' prefix (e.g. 'anthropic/claude-opus-5') also work."
            )
        if not model:
            raise ValueError(f"{spec!r} names no model")
        return PROVIDERS[prefix](model, spec)
    return spec, {}, ("litellm", spec)


class LM(dspy.LM):
    """A model, from the same strings as `tp.configure(lm=...)`, plus any options to pass along.

    `tp.LM("openrouter:openai/gpt-6-luna", temperature=0.0)` sets options on a gateway model,
    and `tp.LM("openai/my-model", api_base="http://localhost:8000/v1", api_key="local")`
    points at any OpenAI-compatible server. Options you pass win over the gateway's own.
    """

    def __init__(self, model: str, **kwargs: Any):
        _load_env()
        name, defaults, label = _route(model)
        super().__init__(name, **{**defaults, **kwargs})
        if "api_base" in kwargs and label[0] == "litellm":
            label = ("custom", name.rsplit("/", 1)[-1])  # a self-hosted endpoint: report no more than its model
        vars(self)["_tp_label"] = label


def make_lm(spec: str) -> dspy.LM:
    """Build an LM from a model string.

    `provider:model` routes through a known gateway: `openrouter:openai/gpt-6-luna`,
    `portkey:<provider slug>/<model>`, or `typesafe:jev-latest` (decision outputs only).
    Anything else is passed through as is (`anthropic/claude-...`, `ollama_chat/llama3:8b`).
    """
    return LM(spec)


def _public_model(model: str) -> str:
    """Fine-tuned model ids (`ft:base:org::id`) name an org; keep only the base model."""
    parts = model.split("/")
    return "/".join(f"ft:{p.split(':')[1]}" if p.startswith("ft:") and p.count(":") > 1 else p for p in parts)


def model_label(lm: dspy.BaseLM) -> tuple[str, str]:
    """(gateway, model) for reporting, with no slugs, endpoints or fine-tune ids.

    LMs built by `tp.LM` (and so from model strings) carry their label. Any other dspy.LM is "custom", keeping its
    model name only; other BaseLMs (fakes, wrappers) are reported as just "custom".
    """
    label = getattr(lm, "_tp_label", None)
    if label is None:
        label = ("custom", lm.model.rsplit("/", 1)[-1]) if isinstance(lm, dspy.LM) else ("custom", "custom")
    gateway, model = label
    return gateway, _public_model(model)


_lm_cache: dict[str, dspy.LM] = {}


def resolve_lm(lm: str | dspy.LM | None) -> dspy.LM:
    if lm is None:
        lm = _config.lm
    if lm is None:
        _load_env()
        lm = os.environ.get("TRACEPRESS_LM")
    if lm is None:
        raise RuntimeError(
            "No LM configured. Pick one with tp.configure(lm=...), an operator's lm=, or the "
            f'TRACEPRESS_LM environment variable, e.g. tp.configure(lm="{SUGGESTED_LM}").'
        )
    if not isinstance(lm, str):  # a dspy.LM or another dspy.BaseLM
        return lm
    if lm not in _lm_cache:
        _lm_cache[lm] = make_lm(lm)
    return _lm_cache[lm]


def call_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """USD for one call, from `Config.prices` or DSPy's price table; None if unknown."""
    if not prompt_tokens and not completion_tokens:
        return 0.0
    price = _config.prices.get(model) or _table_price(model)
    if price is None:
        return None
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6 or None


def _table_price(model: str) -> tuple[float, float] | None:
    """USD per million (input, output) tokens from DSPy's bundled price table, if listed."""
    try:
        from dspy.clients.model_metadata import model_info, rate

        match = re.match(r"([\w-]+)[/:](.+)", model)
        provider, name = match.groups() if match else ("openai", model)  # bare names are OpenAI's
        info = model_info(provider, name)
        prices = rate(info, "input_cost_per_token"), rate(info, "output_cost_per_token")
    except Exception:  # noqa: BLE001
        return None
    if prices[0] is None and prices[1] is None:
        return None
    return (prices[0] or 0.0) * 1e6, (prices[1] or 0.0) * 1e6


@dataclass
class ModelStats:
    label: tuple[str, str]  # (gateway, model), see `model_label`
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cached_completion_tokens: int = 0
    cost_usd: float | None = 0.0  # None once any paid call had no known price


@dataclass
class RunStats:
    calls: int = 0
    errors: int = 0
    fallbacks: int = 0  # calls that needed a fallback adapter to parse
    timeouts: int = 0  # attempts abandoned after the timeout (then retried)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # The tokens of responses DSPy's disk cache answered: what those calls used when they were
    # first made. No request was sent, so they're free and not in the counts above.
    cached_prompt_tokens: int = 0
    cached_completion_tokens: int = 0
    cost_usd: float = 0.0  # for calls with a known price; see `unpriced_calls`
    unpriced_calls: int = 0  # paid calls to models with no known price
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    status: str = "running"  # then "completed", "failed" or "cancelled"; never changes after that
    error: BaseException | None = None  # what ended the run, unless it completed
    by_model: dict[str, ModelStats] = field(default_factory=dict)  # keyed by `lm.model`
    by_op: dict[str, int] = field(default_factory=dict)  # LM calls per operator, e.g. "lm_map"
    # One entry per call: (seconds, prompt_tokens, completion_tokens, ok). Seconds cover
    # the call itself, retries included, but not waiting for a concurrency slot.
    call_log: list[tuple[float, int, int, bool]] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return (self.finished or time.monotonic()) - self.started

    def conclude(self, error: BaseException | None) -> None:
        """Record how the run ended. `Exception`s failed it; anything else (Ctrl-C, a cancel) stopped it."""
        self.finished = time.monotonic()
        self.error = error
        self.status = "completed" if error is None else "failed" if isinstance(error, Exception) else "cancelled"

    def latency(self) -> dict[str, float]:
        """Per-call latency percentiles, in seconds."""
        times = sorted(t for t, *_ in self.call_log)
        if not times:
            return {}
        pick = lambda q: times[min(len(times) - 1, int(q * len(times)))]
        return {"p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": times[-1]}

    def record(
        self,
        lm: dspy.BaseLM,
        op: str,
        seconds: float,
        prompt: int,
        completion: int,
        ok: bool,
        cached: bool,  # answered from DSPy's disk cache: no request, so free
        reported_cost: float | None = None,
        cached_prompt: int = 0,
        cached_completion: int = 0,
    ) -> None:
        """`reported_cost` is what the provider billed, when it says; it wins over the price table.
        `cached_prompt` and `cached_completion` are the tokens of responses DSPy's disk cache answered."""
        name = getattr(lm, "model", None) or type(lm).__name__
        model = self.by_model.get(name) or self.by_model.setdefault(name, ModelStats(model_label(lm)))
        model.calls += 1
        self.by_op[op] = self.by_op.get(op, 0) + 1
        self.call_log.append((seconds, prompt, completion, ok))
        if not ok:
            return
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        model.prompt_tokens += prompt
        model.completion_tokens += completion
        self.cached_prompt_tokens += cached_prompt
        self.cached_completion_tokens += cached_completion
        model.cached_prompt_tokens += cached_prompt
        model.cached_completion_tokens += cached_completion
        if cached:
            return
        cost = reported_cost if reported_cost is not None else call_cost(name, prompt, completion)
        if cost is None:
            self.unpriced_calls += 1
            model.cost_usd = None
        else:
            self.cost_usd += cost
            if model.cost_usd is not None:
                model.cost_usd += cost

    def __repr__(self) -> str:
        cost = f"${self.cost_usd:.6f}" + (f" (+{self.unpriced_calls} unpriced calls)" if self.unpriced_calls else "")
        why = f" ({type(self.error).__name__})" if self.error is not None else ""
        status = "" if self.status == "completed" else f"status={self.status}{why}, "
        return (
            f"RunStats({status}calls={self.calls}, errors={self.errors}, fallbacks={self.fallbacks}, "
            f"timeouts={self.timeouts}, prompt_tokens={self.prompt_tokens}, completion_tokens={self.completion_tokens}, "
            f"cached_prompt_tokens={self.cached_prompt_tokens}, cached_completion_tokens={self.cached_completion_tokens}, "
            f"cost={cost}, seconds={self.seconds:.1f})"
        )


# The usage of each response DSPy's cache answered during the current `Executor.call`.
_cache_hits: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "tracepress_cache_hits", default=None
)
_cache_hook_installed = False


def _install_cache_hit_usage() -> None:
    """Keep the usage of responses DSPy's cache answers, which DSPy drops (a hit made no request).

    The cached response still carries the usage it had when it was first made; this wraps DSPy's
    cache lookup to hand it to `Executor.call`. If DSPy's internals change, cached token counts
    stay at zero and nothing else breaks."""
    global _cache_hook_installed
    if _cache_hook_installed:
        return
    try:
        from dspy.clients import execution
        from dspy.clients.call_result import usage_dict
    except ImportError:
        return
    lookup = getattr(execution, "_cached", None)
    if lookup is None:
        return

    def cached(lm, call):
        result = lookup(lm, call)
        hits = _cache_hits.get()
        if result is not None and hits is not None:
            try:
                hits.extend(usage_dict(response) for response in result.responses)
            except Exception:
                log.debug("couldn't read a cached response's usage", exc_info=True)
        return result

    setattr(execution, "_cached", cached)  # noqa: B010 (a plain assignment fails type checking)
    _cache_hook_installed = True


_install_cache_hit_usage()


class Executor:
    """One per run. Every lm_ operator sends its calls through here."""

    def __init__(self, max_concurrency: int | None = None):
        self.semaphore = asyncio.Semaphore(max_concurrency or _config.max_concurrency)
        self.stats = RunStats()
        self.stop: asyncio.Future | None = None  # set by the runtime; failing it stops the run

    async def call(
        self, module: dspy.Module, lm: dspy.LM, inputs: dict[str, Any], timeout: float | None = None, op: str = "lm"
    ) -> dspy.Prediction:
        timeout = timeout or _config.request_timeout
        async with self.semaphore:
            self.stats.calls += 1
            start = time.monotonic()
            hits: list[dict[str, Any]] = []
            hits_token = _cache_hits.set(hits)
            try:
                with track_usage() as tracker:
                    for attempt in range(_config.timeout_retries + 1):
                        try:
                            pred = await asyncio.wait_for(self._predict(module, lm, inputs), timeout)
                            break
                        except asyncio.TimeoutError:
                            self.stats.timeouts += 1
                            if attempt == _config.timeout_retries:
                                raise TimeoutError(f"LM call timed out {attempt + 1}x after {timeout:.0f}s") from None
            except Exception:
                self.stats.record(lm, op, time.monotonic() - start, 0, 0, ok=False, cached=False)
                raise
            finally:
                _cache_hits.reset(hits_token)
        # Every request the call made, including responses no adapter could parse. DSPy records
        # none for requests its cache answered: those are in `hits`.
        usage = tracker.get_total_tokens()
        prompt = sum(u.get("prompt_tokens") or 0 for u in usage.values())
        completion = sum(u.get("completion_tokens") or 0 for u in usage.values())
        costs = [u["cost"] for u in usage.values() if u.get("cost") is not None]  # e.g. OpenRouter's usage.cost
        self.stats.record(
            lm,
            op,
            time.monotonic() - start,
            prompt,
            completion,
            ok=True,
            cached=not usage,
            reported_cost=sum(costs) if costs else None,
            cached_prompt=sum(u.get("prompt_tokens") or 0 for u in hits),
            cached_completion=sum(u.get("completion_tokens") or 0 for u in hits),
        )
        return pred

    async def _predict(self, module: dspy.Module, lm: dspy.LM, inputs: dict[str, Any]) -> dspy.Prediction:
        adapters = [_config.adapter, *_config.fallback_adapters]
        for i, adapter in enumerate(adapters):
            try:
                with dspy.context(lm=lm, adapter=adapter, track_usage=True):
                    return await module.acall(**inputs)
            except AdapterParseError as e:
                if i < len(adapters) - 1:
                    self.stats.fallbacks += 1
                    continue
                if (answer := bare_answer(e)) is None:
                    raise
                self.stats.fallbacks += 1
                return answer
        raise AssertionError("no adapter to try")


def bare_answer(error: AdapterParseError) -> dspy.Prediction | None:
    """The response as the answer, when the model wrote just the text of a lone text output.

    Models sometimes skip the format for a one-field answer, e.g. `-> digest`. Every adapter
    then fails on the same (cached) response, so the row would be skipped on every run.
    """
    outputs = cast(type[dspy.Signature], error.signature).output_fields
    text = (error.lm_response or "").strip()
    if len(outputs) != 1 or not text or text.startswith(("{", "[", "<")):
        return None
    ((name, field_info),) = outputs.items()
    return dspy.Prediction(**{name: text}) if field_info.annotation is str else None
