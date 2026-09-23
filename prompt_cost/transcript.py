"""Exact list-price cost of a real Claude Code session from its JSONL transcript.

Every assistant message in a Claude Code transcript carries the provider's own
``usage`` block (uncached input, cache writes split by 5m/1h TTL, cache reads,
output, thinking, server-tool counts, speed, inference_geo). Pricing those
fields gives the session's actual usage at the selected platform's list prices
-- no token estimation. Transcripts do not record which platform served the
request, so callers choose ``--platform`` and, for Vertex, ``--endpoint``.

A streamed message is written as several JSONL lines sharing one message id;
they are collapsed to one request. Subagent transcripts live next to the
session file under ``<session-id>/subagents/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .pricing import TTL_SECONDS, ModelPrice, platform_problems, resolve_model
from .sim import price_usage

PROJECTS_DIR = Path.home() / ".claude" / "projects"
# Models whose 1M-context beta billed a premium above 200k input tokens; the
# current pricing page only states that Claude 4.6+ has no such premium.
LONG_CONTEXT_PREMIUM_MODELS = {"claude-sonnet-4-5", "claude-sonnet-4-0"}


@dataclass
class UsageRow:
    stream: str  # "main" or subagent name
    message_id: str
    model: str
    timestamp: float
    uncached: int
    write_5m: int
    write_1h: int
    read: int
    output: int
    thinking: int
    web_searches: int
    fast: bool
    geo_us: bool
    batch: bool
    cost: dict[str, float]
    gap: float | None = None  # since previous request in the same stream
    cache_note: str = ""
    miss_penalty: float = 0.0  # extra USD paid because a live cache had expired
    platform: str = "anthropic"
    endpoint: str = "global"

    @property
    def total_input(self) -> int:
        return self.uncached + self.write_5m + self.write_1h + self.read


@dataclass
class TranscriptResult:
    files: list[Path]
    rows: list[UsageRow]
    skipped: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    platform: str = "anthropic"
    endpoint: str = "global"

    def total(self, key: str) -> float:
        return sum(r.cost[key] for r in self.rows)

    def tokens(self, attr: str) -> int:
        return sum(getattr(r, attr) for r in self.rows)

    def uncached_equivalent(self) -> float:
        """What the same requests would cost with no prompt caching."""
        total = 0.0
        for r in self.rows:
            m = resolve_model(r.model)
            total += price_usage(
                m,
                uncached=r.total_input,
                output=r.output,
                web_searches=r.web_searches,
                fast=r.fast,
                geo_us=r.geo_us,
                batch=r.batch,
                platform=self.platform,
                endpoint=self.endpoint,
            )["total"]
        return total


def find_transcript(ref: str) -> Path:
    """Path, session id, or "latest" (newest transcript on this machine)."""
    p = Path(ref).expanduser()
    if p.is_file():
        return p
    if ref == "latest":
        candidates = [f for f in PROJECTS_DIR.glob("*/*.jsonl")]
        if not candidates:
            raise FileNotFoundError(f"no transcripts under {PROJECTS_DIR}")
        return max(candidates, key=lambda f: f.stat().st_mtime)
    matches = list(PROJECTS_DIR.glob(f"*/{ref}*.jsonl"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"no transcript matching {ref!r} under {PROJECTS_DIR}")
    raise FileNotFoundError(f"{ref!r} is ambiguous: " + ", ".join(str(m) for m in matches[:5]))


def _ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _read_stream(path: Path, stream: str, result: TranscriptResult) -> list[UsageRow]:
    by_id: dict[str, tuple[float, dict[str, Any], str, bool]] = {}
    for line in path.read_text(errors="replace").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "assistant":
            continue
        msg = d.get("message") or {}
        usage = msg.get("usage")
        if not usage:
            continue
        mid = msg.get("id") or d.get("requestId") or d.get("uuid")
        ts = _ts(d["timestamp"]) if d.get("timestamp") else 0.0
        side = bool(d.get("isSidechain")) and stream == "main"
        prev = by_id.get(mid)
        if prev is None:
            by_id[mid] = (ts, usage, msg.get("model", ""), side)
        else:
            # Keep the earliest timestamp and the most complete usage block.
            best = (
                usage
                if usage.get("output_tokens", 0) >= prev[1].get("output_tokens", 0)
                else prev[1]
            )
            by_id[mid] = (min(ts, prev[0]), best, prev[2] or msg.get("model", ""), prev[3])

    rows = []
    for mid, (ts, u, model_id, side) in by_id.items():
        try:
            model = resolve_model(model_id)
        except KeyError:
            result.skipped[model_id or "<none>"] = result.skipped.get(model_id or "<none>", 0) + 1
            continue
        stu = u.get("server_tool_use") or {}
        fast = u.get("speed") == "fast"
        geo_us = u.get("inference_geo") == "us"
        batch = u.get("service_tier") == "batch"
        row = UsageRow(
            stream=f"{stream}:sidechain" if side else stream,
            message_id=mid,
            model=model.model_id,
            timestamp=ts,
            uncached=0,
            write_5m=0,
            write_1h=0,
            read=0,
            output=0,
            thinking=int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
            web_searches=int(stu.get("web_search_requests") or 0),
            fast=fast,
            geo_us=geo_us,
            batch=batch,
            cost=price_usage(model, web_searches=int(stu.get("web_search_requests") or 0)),
            platform=result.platform,
            endpoint=result.endpoint,
        )
        for attempt_model_id, a in _billed_attempts(u, model_id, mid, result):
            try:
                am = resolve_model(attempt_model_id)
            except KeyError:
                result.warnings.append(f"{mid}: attempt on unpriced model {attempt_model_id}")
                continue
            errors, notes = platform_problems(
                am, result.platform, result.endpoint, batch=batch, web_searches=row.web_searches
            )
            result.warnings.extend(errors + notes)
            created = int(a.get("cache_creation_input_tokens") or 0)
            split = a.get("cache_creation") or {}
            w5 = int(split.get("ephemeral_5m_input_tokens") or 0)
            w1 = int(split.get("ephemeral_1h_input_tokens") or 0)
            if created and w5 + w1 != created:
                result.warnings.append(f"{mid}: no 5m/1h split for cache writes; priced as 5m")
                w5, w1 = created, 0
            part = price_usage(
                am,
                uncached=int(a.get("input_tokens") or 0),
                write_5m=w5,
                write_1h=w1,
                read=int(a.get("cache_read_input_tokens") or 0),
                output=int(a.get("output_tokens") or 0),
                fast=fast and am.fast_input is not None,
                geo_us=geo_us,
                batch=batch,
                platform=result.platform,
                endpoint=result.endpoint,
            )
            row.cost = {k: row.cost[k] + part[k] for k in row.cost}
            row.uncached += int(a.get("input_tokens") or 0)
            row.write_5m += w5
            row.write_1h += w1
            row.read += int(a.get("cache_read_input_tokens") or 0)
            row.output += int(a.get("output_tokens") or 0)
        if model.model_id in LONG_CONTEXT_PREMIUM_MODELS and row.total_input > 200_000:
            result.warnings.append(
                f"{mid}: {row.total_input:,} input tokens on {model.name}; the 1M-context beta "
                "on this model carried a >200k premium that the current pricing page no "
                "longer lists, so this row may be under-priced"
            )
        rows.append(row)
    rows.sort(key=lambda r: r.timestamp)
    for name in {r.stream for r in rows}:
        _annotate_cache([r for r in rows if r.stream == name])
    return rows


def _billed_attempts(
    u: dict[str, Any], model_id: str, mid: str, result: TranscriptResult
) -> list[tuple[str, dict[str, Any]]]:
    """(model, usage) for each billed attempt behind one message.

    With a server-side refusal fallback, ``usage.iterations`` is the per-attempt
    source of truth and top-level usage covers only the final attempt. An
    attempt declined before any output is reported but not billed; a
    mid-stream decline bills what it streamed.
    """
    its = u.get("iterations") or []
    if len(its) <= 1:
        return [(model_id, u)]
    billed = []
    for i, it in enumerate(its):
        final = i == len(its) - 1
        if not final and not it.get("output_tokens"):
            continue
        if not final:
            result.warnings.append(
                f"{mid}: {it.get('model', model_id)} declined mid-stream before a fallback; "
                "its attempt is priced as reported (docs confirm only the streamed output "
                "is billed, so input for this attempt may be over-counted)"
            )
        billed.append((it.get("model") or model_id, it))
    return billed


def _annotate_cache(rows: list[UsageRow]) -> None:
    """Flag requests whose big cache write followed an idle gap past the TTL.

    Heuristic: the previous request in the stream had a prefix of P tokens;
    this one read less than half of it after an idle gap longer than the TTL
    that was written. The penalty is what re-writing that prefix cost over
    reading it.
    """
    prev: UsageRow | None = None
    for r in rows:
        if prev is not None:
            r.gap = r.timestamp - prev.timestamp
            prev_prefix = prev.read + prev.write_5m + prev.write_1h
            ttl = "1h" if prev.write_1h or (not prev.write_5m and r.write_1h) else "5m"
            rewritten = r.write_5m + r.write_1h
            if prev_prefix and r.read < prev_prefix * 0.5 and rewritten > 0:
                m = resolve_model(r.model)
                lost = min(prev_prefix - r.read, rewritten)
                wttl = "1h" if r.write_1h >= r.write_5m else "5m"
                w5, w1 = (lost, 0) if wttl == "5m" else (0, lost)

                def cost(row: UsageRow = r, model: ModelPrice = m, **tokens: int) -> float:
                    return price_usage(
                        model,
                        fast=row.fast and model.fast_input is not None,
                        geo_us=row.geo_us,
                        batch=row.batch,
                        platform=row.platform,
                        endpoint=row.endpoint,
                        **tokens,
                    )["total"]

                wrote = cost(write_5m=w5, write_1h=w1)
                would_read = cost(read=lost)
                penalty = wrote - would_read
                if r.gap > TTL_SECONDS[ttl]:
                    r.cache_note = f"expired after {r.gap / 60:.0f}m idle (> {ttl})"
                    r.miss_penalty = penalty
                elif r.model != prev.model:
                    r.cache_note = "model switch (caches are per-model)"
                else:
                    r.cache_note = "prefix changed (cache invalidated)"
                    r.miss_penalty = penalty
        prev = r


def load_transcript(
    path: Path,
    include_subagents: bool = True,
    platform: str = "anthropic",
    endpoint: str = "global",
) -> TranscriptResult:
    """Price a session. Transcripts do not record which platform served them,
    so ``platform``/``endpoint`` say whose price list to apply."""
    result = TranscriptResult(files=[path], rows=[], platform=platform, endpoint=endpoint)
    result.rows += _read_stream(path, "main", result)
    sub_dir = path.with_suffix("") / "subagents"
    if include_subagents and sub_dir.is_dir():
        for f in sorted(sub_dir.glob("*.jsonl")):
            result.files.append(f)
            result.rows += _read_stream(f, f.stem, result)
    result.rows.sort(key=lambda r: r.timestamp)
    return result
