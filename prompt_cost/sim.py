"""Prompt-cache simulator and cost arithmetic.

The simulator replays a timed sequence of API requests against a model of the
Claude prompt cache:

* Caching is a prefix match over the rendered prompt (tools -> system ->
  messages). A request reads the longest prefix that an earlier request wrote
  and that has not expired.
* An entry's lifetime (5m or 1h) runs from the START of the request that wrote
  or last read it -- generation time counts against the TTL. A read refreshes
  the entry at no extra cost, along with every shorter cached prefix inside it
  (assumption: the docs say reads refresh "the entry"; shorter prefixes are
  part of what was read).
* Writes are billed only for the tokens past the cache hit, up to the last
  breakpoint. Prefixes shorter than the model's minimum cacheable length are
  never written.
* Generated text becomes input on the next request of the same conversation.
  Thinking is retained during tool-result continuations. On older models it
  is removed when ordinary user content is added, changing the cached prefix.

Checked against ~49k consecutive request pairs in real Claude Code
transcripts: in ~98% the next request read exactly the previous request's
cache reads + writes, and prompt growth always included prior thinking.

Not modeled: the few uncached tail tokens real requests carry after the last
breakpoint (typically 2), the 20-block lookback window, cache isolation across workspaces,
and parallel requests (an entry is readable only once the writer starts
streaming). The report flags overlapping requests.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

from .pricing import (
    BATCH_MULT,
    TTL_SECONDS,
    US_GEO_MULT,
    VERTEX_BATCH_OVERRIDES,
    VERTEX_ENDPOINT_MULT,
    VERTEX_LONG_CONTEXT,
    VERTEX_LONG_CONTEXT_THRESHOLD,
    VERTEX_LONG_CONTEXT_THRESHOLDS,
    WEB_SEARCH_USD,
    ModelPrice,
    cache_policy,
    platform_problems,
    provider_rates,
)


@dataclass(frozen=True)
class Segment:
    label: str
    tokens: int
    digest: str
    # Explicit cache_control marker after this segment (e.g. end of system).
    breakpoint_after: bool = False
    kind: str = "text"


@dataclass
class Request:
    label: str
    start: float  # seconds on a common clock
    duration: float
    new_input: list[Segment]
    output_tokens: int  # everything billed as output, thinking included
    thinking_tokens: int = 0
    output_digest: str = ""
    web_searches: int = 0
    fresh_conversation: bool = False
    counted: bool = True  # False = synthetic warm-up, excluded from totals
    tool_result_only: bool = False
    thinking_digest: str = ""


@dataclass(frozen=True)
class Settings:
    model: ModelPrice
    ttl: str = "5m"  # 5m | 1h
    # auto   = breakpoint after the stable context + on the last block
    # system = breakpoint after the stable context only
    # tail   = top-level automatic caching only (last block)
    # none   = no caching
    caching: str = "auto"
    batch: bool = False
    geo_us: bool = False
    fast: bool = False
    platform: str = "anthropic"
    endpoint: str = "global"
    region: str = "us-east-1"  # Bedrock source region

    def validate(self) -> list[str]:
        errors, _ = platform_problems(
            self.model, self.platform, self.endpoint, batch=self.batch, region=self.region
        )
        if self.platform == "vertex":
            if self.fast:
                errors.append("fast mode is not available on Vertex AI")
            if self.geo_us:
                errors.append("inference_geo is first-party only; on Vertex pick --endpoint us")
        policy = cache_policy(self.model, self.platform)
        if self.caching != "none" and self.ttl not in policy.ttls:
            errors.append(f"ttl must be one of {', '.join(policy.ttls)} (got {self.ttl!r})")
        if not policy.simulated and self.caching != "none":
            errors.append(
                f"cache simulation is unavailable for {self.model.name} on {self.platform}; "
                "use --caching none, or the usage command with recorded cached-token counts"
            )
        if self.caching not in {"auto", "system", "tail", "none"}:
            errors.append(f"caching must be auto, system, tail, or none (got {self.caching!r})")
        if self.fast and self.platform in {"anthropic", "vertex"} and self.model.fast_input is None:
            errors.append(f"fast mode is not available on {self.model.name}")
        if self.fast and self.batch:
            errors.append("fast mode is not available with the Batch API")
        if self.geo_us and not self.model.geo_supported:
            errors.append(f"inference_geo is not supported on {self.model.name} (API returns 400)")
        if self.platform in {"openai", "bedrock"}:
            if self.geo_us:
                errors.append("--geo applies to the Claude API; select a supported --endpoint")
            try:
                rates = provider_rates(
                    self.model,
                    self.platform,
                    self.endpoint,
                    self.region,
                    batch=self.batch,
                    fast=self.fast,
                )
                if self.caching != "none" and rates.cache_read is None:
                    errors.append("cached-input pricing is unavailable for this model and tier")
            except ValueError as exc:
                errors.append(str(exc))
        return errors


def price_usage(
    model: ModelPrice,
    *,
    uncached: int = 0,
    write_5m: int = 0,
    write_1h: int = 0,
    read: int = 0,
    output: int = 0,
    web_searches: int = 0,
    fast: bool = False,
    geo_us: bool = False,
    batch: bool = False,
    platform: str = "anthropic",
    endpoint: str = "global",
    region: str = "us-east-1",
    write: int = 0,
) -> dict[str, float]:
    """USD cost of one request's usage.

    First-party: cache multipliers apply on top of fast-mode base rates, then
    data residency (1.1x) and batch (0.5x) apply to every token category.
    Models with a prompt-length tier (Claude Haiku 5.5) switch to the long
    rates once total input, cache categories included, passes the threshold.
    Vertex: the same multipliers on Vertex list prices, times the endpoint
    multiplier, plus Vertex's long-context and published batch exceptions.
    """
    if any(n < 0 for n in (uncached, write_5m, write_1h, read, output, web_searches, write)):
        raise ValueError("usage counters must be nonnegative")
    if platform in {"openai", "bedrock"}:
        if geo_us:
            raise ValueError("inference_geo applies to the Claude API")
        rates = provider_rates(
            model,
            platform,
            endpoint,
            region,
            batch=batch,
            fast=fast,
            total_input=uncached + write_5m + write_1h + write + read,
        )

        def charge(tokens: int, rate: float | None, category: str) -> float:
            if tokens and rate is None:
                raise ValueError(f"{category} is unsupported for {model.name} on {platform}")
            return tokens * (rate or 0.0) / 1_000_000

        if web_searches:
            raise ValueError("web-search tool fees are not modeled for OpenAI or Bedrock")
        parts = {
            "input": charge(uncached, rates.input, "input"),
            "cache_write": (
                charge(write, rates.cache_write, "cache writes")
                + charge(write_5m, rates.write_5m, "5m cache writes")
                + charge(write_1h, rates.write_1h, "1h cache writes")
            ),
            "cache_read": charge(read, rates.cache_read, "cache reads"),
            "output": charge(output, rates.output, "output"),
            "web_search": 0.0,
        }
        parts["total"] = sum(parts.values())
        return parts
    if model.provider != "anthropic":
        raise ValueError(f"{model.name} cannot be priced on {platform}")
    if write:
        raise ValueError("Claude cache writes require a 5m or 1h TTL")
    base_in = model.fast_input if fast and model.fast_input else model.input
    base_out = model.fast_output if fast and model.fast_output else model.output
    total_in = uncached + write_5m + write_1h + read + write
    if (
        platform == "anthropic"
        and model.long_context_threshold is not None
        and total_in > model.long_context_threshold
        and model.long_input is not None
        and model.long_output is not None
    ):
        base_in, base_out = model.long_input, model.long_output
    regional_mult = 1.0
    batch_in = batch_out = None
    if platform == "vertex":
        regional_mult = VERTEX_ENDPOINT_MULT.get(endpoint, 1.0)
        long_rates = VERTEX_LONG_CONTEXT.get(model.model_id)
        threshold = VERTEX_LONG_CONTEXT_THRESHOLDS.get(
            model.model_id, VERTEX_LONG_CONTEXT_THRESHOLD
        )
        if long_rates and total_in >= threshold:
            base_in, base_out = long_rates
        override = VERTEX_BATCH_OVERRIDES.get((model.model_id, endpoint))
        if batch and override:
            batch_in, batch_out = override
    mult = regional_mult * (US_GEO_MULT if geo_us else 1.0) * (BATCH_MULT if batch else 1.0)
    per = mult / 1_000_000
    parts = {
        "input": uncached * base_in * per,
        "cache_write": (write_5m * base_in * 1.25 + write_1h * base_in * 2.0) * per,
        "cache_read": read * base_in * model.cache_read_mult * per,
        "output": output * base_out * per,
        "web_search": web_searches * WEB_SEARCH_USD,
    }
    if batch_in is not None and batch_out is not None:
        parts["input"] = uncached * batch_in * regional_mult / 1_000_000
        parts["output"] = output * batch_out * regional_mult / 1_000_000
    parts["total"] = sum(parts.values())
    return parts


def unit_rates(model: ModelPrice, settings: Settings) -> dict[str, float | None]:
    """Effective USD per MTok for each token category under ``settings``."""

    if settings.platform in {"openai", "bedrock"}:
        rates = provider_rates(
            model,
            settings.platform,
            settings.endpoint,
            settings.region,
            batch=settings.batch,
            fast=settings.fast,
        )
        if model.provider == "openai":
            return {
                "input": rates.input,
                "cache-write": rates.cache_write,
                "cache-read": rates.cache_read,
                "output": rates.output,
            }
        return {
            "input": rates.input,
            "5m-write": rates.write_5m,
            "1h-write": rates.write_1h,
            "cache-read": rates.cache_read,
            "output": rates.output,
        }

    def rate(**tokens: int) -> float:
        return price_usage(
            model,
            fast=settings.fast,
            geo_us=settings.geo_us,
            batch=settings.batch,
            platform=settings.platform,
            endpoint=settings.endpoint,
            region=settings.region,
            **tokens,
        )["total"]

    # Measure at 50K tokens (below every long-context threshold), report per MTok.
    n, scale = 50_000, 20
    return {
        "input": rate(uncached=n) * scale,
        "5m-write": rate(write_5m=n) * scale,
        "1h-write": rate(write_1h=n) * scale,
        "cache-read": rate(read=n) * scale,
        "output": rate(output=n) * scale,
    }


@dataclass
class RequestResult:
    label: str
    start: float
    duration: float
    gap: float | None  # since the previous request finished
    total_input: int
    uncached: int
    cache_write: int
    cache_read: int
    output: int
    thinking: int
    web_searches: int
    cost: dict[str, float]
    cache_event: str
    counted: bool = True


@dataclass
class SimResult:
    settings: Settings
    rows: list[RequestResult]
    warnings: list[str] = field(default_factory=list)

    @property
    def counted(self) -> list[RequestResult]:
        return [r for r in self.rows if r.counted]

    def total(self, key: str) -> float:
        return sum(r.cost[key] for r in self.counted)

    def tokens(self, attr: str) -> int:
        return sum(getattr(r, attr) for r in self.counted)


@dataclass
class PolicyComparison:
    total: float
    warnings: list[str]
    cold_cache_total: float | None = None


@dataclass
class _Entry:
    tokens: int
    expires: float
    touched: float


def _fmt_secs(s: float) -> str:
    s = int(round(s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def simulate(
    prefix: list[Segment],
    requests: list[Request],
    settings: Settings,
    *,
    cold_cache: bool = False,
) -> SimResult:
    errors = settings.validate()
    if errors:
        raise ValueError("; ".join(errors))
    model = settings.model
    policy = cache_policy(model, settings.platform)
    ttl = TTL_SECONDS[settings.ttl]
    cache: dict[str, _Entry] = {}
    history: list[Segment] = []
    rows: list[RequestResult] = []
    warnings: list[str] = list(
        platform_problems(
            model,
            settings.platform,
            settings.endpoint,
            batch=settings.batch,
            web_searches=sum(r.web_searches for r in requests),
            region=settings.region,
        )[1]
    )
    prev_end: float | None = None
    prev_start: float | None = None
    if model.provider == "openai" and settings.caching != "none":
        warnings.append(
            "OpenAI cache reuse is estimated from matching message boundaries and the "
            "minimum 30m lifetime; routing, hidden context, and lookback limits can change hits."
        )
    if model.provider == "openai" and any(r.thinking_tokens for r in requests):
        warnings.append(
            "Reasoning tokens are billed as output and excluded from replayed visible history; "
            "use recorded usage for server-managed or encrypted reasoning context."
        )

    for index, req in enumerate(sorted(requests, key=lambda r: r.start)):
        if req.fresh_conversation:
            history = []
        if model.provider == "openai" or (
            not model.keeps_prior_thinking and not req.tool_result_only and req.new_input
        ):
            history = [segment for segment in history if segment.kind != "thinking"]
        if cold_cache:
            cache.clear()
        segs = prefix + history + req.new_input

        # Running prefix identity + token count at each segment boundary.
        cum: list[int] = []
        keys: list[str] = []
        h = hashlib.sha256()
        total = 0
        for seg in segs:
            h.update(seg.kind.encode())
            h.update(b"\x00")
            h.update(str(seg.tokens).encode())
            h.update(b"\x00")
            h.update(seg.digest.encode())
            h.update(b"\x00")
            total += seg.tokens
            cum.append(total)
            keys.append(h.hexdigest())

        breakpoints: list[int] = []
        if settings.caching in {"auto", "system"}:
            breakpoints += [i for i, s in enumerate(segs) if s.breakpoint_after]
        if settings.caching in {"auto", "tail"} and segs:
            breakpoints.append(len(segs) - 1)

        # Longest live hit, and the longest entry that exists but expired.
        hit_idx, stale_idx = -1, -1
        for i, key in enumerate(keys):
            entry = cache.get(key)
            if entry is None:
                continue
            if entry.expires > req.start:
                hit_idx = i
            else:
                stale_idx = i
        read = cum[hit_idx] if hit_idx >= 0 else 0
        stale_info = None
        if stale_idx > hit_idx:
            stale_info = (cum[stale_idx] - read, req.start - cache[keys[stale_idx]].touched)
        # A hit uses every cached prefix inside it, so all of them refresh
        # (e.g. the system-prompt entry stays warm while a conversation runs).
        for i in range(hit_idx + 1):
            live = cache.get(keys[i])
            if live is not None and live.expires > req.start:
                live.expires = req.start + ttl
                live.touched = req.start

        write_end = read
        for b in sorted(set(breakpoints)):
            if cum[b] > read and cum[b] >= policy.min_cacheable:
                cache[keys[b]] = _Entry(cum[b], req.start + ttl, req.start)
                write_end = max(write_end, cum[b])
        write = write_end - read
        uncached = total - read - write

        if settings.caching == "none":
            event = "caching off"
        elif stale_info is not None:
            lost, idle = stale_info
            event = f"EXPIRED: {lost:,} tok re-written (idle {_fmt_secs(idle)} > {settings.ttl})"
        elif read == 0 and write == 0 and total < policy.min_cacheable:
            event = f"below min cacheable ({policy.min_cacheable:,})"
        elif read == 0:
            event = "cold write"
        else:
            event = f"hit {read / total:.0%}"

        if prev_start is not None and prev_end is not None and req.start < prev_end:
            warnings.append(
                f"{req.label} starts before the previous request finished; "
                "the simulator assumes its cache writes were already readable"
            )

        cost = price_usage(
            model,
            uncached=uncached,
            write_5m=write if settings.ttl == "5m" else 0,
            write_1h=write if settings.ttl == "1h" else 0,
            read=read,
            output=req.output_tokens,
            web_searches=req.web_searches,
            fast=settings.fast,
            geo_us=settings.geo_us,
            batch=settings.batch,
            platform=settings.platform,
            endpoint=settings.endpoint,
            region=settings.region,
            write=write if settings.ttl == "30m" else 0,
        )
        rows.append(
            RequestResult(
                label=req.label,
                start=req.start,
                duration=req.duration,
                gap=None if prev_end is None else req.start - prev_end,
                total_input=total,
                uncached=uncached,
                cache_write=write,
                cache_read=read,
                output=req.output_tokens,
                thinking=req.thinking_tokens,
                web_searches=req.web_searches,
                cost=cost,
                cache_event=event,
                counted=req.counted,
            )
        )

        history += req.new_input
        if req.thinking_tokens:
            history.append(
                Segment(
                    f"{req.label}:thinking",
                    req.thinking_tokens,
                    req.thinking_digest or f"thinking:{index}",
                    kind="thinking",
                )
            )
        history.append(
            Segment(
                f"{req.label}:assistant",
                req.output_tokens - req.thinking_tokens,
                req.output_digest or f"out:{index}",
                kind="assistant",
            )
        )
        prev_start, prev_end = req.start, req.start + req.duration

    if settings.batch and settings.caching != "none":
        warnings.append(
            "Batch API cache hits are best-effort; real batch hit rates are "
            "usually lower than simulated"
        )
    return SimResult(settings, rows, warnings)


def policy_comparisons(
    prefix: list[Segment], requests: list[Request], settings: Settings
) -> dict[str, PolicyComparison]:
    """Alternative totals with their assumptions and cache-miss comparisons."""
    variants = {"no caching": replace(settings, caching="none")}
    policy = cache_policy(settings.model, settings.platform)
    if policy.simulated:
        for ttl in policy.ttls:
            variants[f"{ttl} TTL"] = replace(
                settings,
                ttl=ttl,
                caching=settings.caching if settings.caching != "none" else "auto",
            )
    if not settings.batch and not settings.fast:
        batch_label = (
            "batch (published rates)"
            if settings.platform in {"openai", "bedrock"}
            else "batch (50% off)"
        )
        variants[batch_label] = replace(
            settings,
            batch=True,
            caching="none" if settings.platform == "bedrock" else settings.caching,
        )
    comparisons = {}
    for name, variant in variants.items():
        if variant.validate():
            continue
        result = simulate(prefix, requests, variant)
        cold_total = None
        if variant.batch and variant.caching != "none":
            result.warnings.append(
                "Batch comparison reuses the supplied request timings; cache hits are an "
                "optimistic timing assumption. The cold-cache total assumes every request "
                "misses while retaining the selected cache-write policy."
            )
            cold_total = simulate(prefix, requests, variant, cold_cache=True).total("total")
        comparisons[name] = PolicyComparison(result.total("total"), result.warnings, cold_total)
    return comparisons


def what_if(prefix: list[Segment], requests: list[Request], settings: Settings) -> dict[str, float]:
    """Numeric alternative totals; use policy_comparisons for assumptions."""
    return {
        name: comparison.total
        for name, comparison in policy_comparisons(prefix, requests, settings).items()
    }
