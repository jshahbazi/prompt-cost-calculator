"""Price recorded Claude Code usage at a selected list-rate snapshot.

Every assistant message in a Claude Code transcript carries the API's own
``usage`` block (uncached input, cache writes split by 5m/1h TTL, cache reads,
output, thinking, server-tool counts, speed, inference_geo). Pricing those
fields avoids token estimation. Unpriced billable attempts make coverage
incomplete; warnings record missing TTL details and other pricing assumptions.
The result is a list-price calculation, not a subscription invoice.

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
class UsageAttempt:
    """One billed model attempt, retained for model-specific comparisons."""

    model: str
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
    platform: str = "anthropic"
    endpoint: str = "global"

    @property
    def total_input(self) -> int:
        return self.uncached + self.write_5m + self.write_1h + self.read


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
    attempts: list[UsageAttempt] = field(default_factory=list)
    complete: bool = True

    @property
    def total_input(self) -> int:
        return self.uncached + self.write_5m + self.write_1h + self.read

    @property
    def priced_attempts(self) -> list[UsageAttempt | UsageRow]:
        """Also support callers constructing a legacy single-attempt row."""
        return [*self.attempts] if self.attempts else [self]


@dataclass
class TranscriptResult:
    files: list[Path]
    rows: list[UsageRow]
    skipped: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    platform: str = "anthropic"
    endpoint: str = "global"

    @property
    def complete(self) -> bool:
        """Whether every reported billable attempt could be priced."""
        return not self.skipped

    @property
    def status(self) -> str:
        return "complete" if self.complete else "incomplete"

    def total(self, key: str) -> float:
        return sum(r.cost[key] for r in self.rows)

    def tokens(self, attr: str) -> int:
        return sum(getattr(r, attr) for r in self.rows)

    def uncached_equivalent(self) -> float:
        """What the same requests would cost with no prompt caching."""
        total = 0.0
        for r in self.rows:
            for a in r.priced_attempts:
                total += price_usage(
                    resolve_model(a.model),
                    uncached=a.total_input,
                    output=a.output,
                    web_searches=a.web_searches,
                    fast=a.fast,
                    geo_us=a.geo_us,
                    batch=a.batch,
                    platform=a.platform,
                    endpoint=a.endpoint,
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


def _model_key(model_id: str) -> str:
    try:
        return resolve_model(model_id).model_id
    except KeyError:
        return model_id


def _merge_usage(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Merge cumulative stream snapshots without summing repeated counters."""
    merged = dict(previous)
    for key, value in current.items():
        old = merged.get(key)
        if isinstance(old, dict) and isinstance(value, dict):
            merged[key] = _merge_usage(old, value)
        elif key == "iterations" and isinstance(old, list) and isinstance(value, list):
            attempts = list(old)
            for i, attempt in enumerate(value):
                if i < len(attempts) and isinstance(attempts[i], dict):
                    old_model, new_model = attempts[i].get("model"), attempt.get("model")
                    if old_model and new_model and _model_key(old_model) != _model_key(new_model):
                        attempts[i] = dict(attempt)
                    else:
                        attempts[i] = _merge_usage(attempts[i], attempt)
                else:
                    attempts.append(attempt)
            merged[key] = attempts
        elif isinstance(old, (int, float)) and isinstance(value, (int, float)):
            merged[key] = max(old, value)
        elif value is not None:
            merged[key] = value
    # Stream deltas may publish the final attempt's counters at the top level
    # while omitting the iterations array. Carry those cumulative updates into
    # the recorded final attempt instead of freezing its earlier output count.
    iterations = merged.get("iterations")
    if iterations and not current.get("iterations"):
        iterations = list(iterations)
        iterations[-1] = _merge_usage(iterations[-1], current)
        merged["iterations"] = iterations
    return merged


def _has_billable_usage(usage: dict[str, Any]) -> bool:
    return (
        any(
            int(usage.get(key) or 0) > 0
            for key in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens",
            )
        )
        or any(int(value or 0) > 0 for value in (usage.get("cache_creation") or {}).values())
        or bool((usage.get("server_tool_use") or {}).get("web_search_requests"))
    )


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
            # Usage counters are cumulative. A partial later snapshot can omit
            # cache TTLs or iterations even when it has a larger output count.
            next_model = msg.get("model") or prev[2]
            previous_usage = prev[1]
            if _model_key(next_model) != _model_key(prev[2]):
                # Top-level usage belongs to the currently reported model,
                # not to the earlier fallback attempt. Keep only the explicit
                # attempt records when switching that cumulative scope.
                previous_attempts = [
                    {**attempt, "model": attempt.get("model") or prev[2]}
                    for attempt in previous_usage.get("iterations") or []
                ]
                previous_usage = {"iterations": previous_attempts}
                if (
                    previous_attempts
                    and not usage.get("iterations")
                    and _model_key(previous_attempts[-1]["model"]) != _model_key(next_model)
                ):
                    # A top-level final delta can omit the prior attempts. Its
                    # newly reported model starts another attempt's counters.
                    usage = {
                        **usage,
                        "iterations": [*previous_attempts, {**usage, "model": next_model}],
                    }
            by_id[mid] = (
                min(ts, prev[0]),
                _merge_usage(previous_usage, usage),
                next_model,
                prev[3],
            )

    rows = []
    for mid, (ts, u, model_id, side) in by_id.items():
        try:
            row_model = resolve_model(model_id).model_id
        except KeyError:
            row_model = model_id or "<none>"
        fast = u.get("speed") == "fast"
        geo_us = u.get("inference_geo") == "us"
        batch = u.get("service_tier") == "batch"
        row = UsageRow(
            stream=f"{stream}:sidechain" if side else stream,
            message_id=mid,
            model=row_model,
            timestamp=ts,
            uncached=0,
            write_5m=0,
            write_1h=0,
            read=0,
            output=0,
            thinking=0,
            web_searches=0,
            fast=fast,
            geo_us=geo_us,
            batch=batch,
            cost={
                key: 0.0
                for key in ("input", "cache_write", "cache_read", "output", "web_search", "total")
            },
            platform=result.platform,
            endpoint=result.endpoint,
        )
        for attempt_model_id, a in _billed_attempts(u, model_id, mid, result):
            try:
                am = resolve_model(attempt_model_id)
            except KeyError:
                if _has_billable_usage(a):
                    key = attempt_model_id or "<none>"
                    result.skipped[key] = result.skipped.get(key, 0) + 1
                    result.warnings.append(f"{mid}: billable attempt on unpriced model {key}")
                    row.complete = False
                continue
            attempt_fast = a.get("speed", "fast" if fast else "standard") == "fast"
            attempt_geo_us = a.get("inference_geo", "us" if geo_us else "global") == "us"
            attempt_batch = a.get("service_tier", "batch" if batch else "standard") == "batch"
            searches = int((a.get("server_tool_use") or {}).get("web_search_requests") or 0)
            errors, notes = platform_problems(
                am,
                result.platform,
                result.endpoint,
                batch=attempt_batch,
                web_searches=searches,
            )
            result.warnings.extend(f"{mid}: {note}" for note in errors + notes)
            if errors:
                if _has_billable_usage(a):
                    result.skipped[am.model_id] = result.skipped.get(am.model_id, 0) + 1
                    row.complete = False
                continue
            created = int(a.get("cache_creation_input_tokens") or 0)
            split = a.get("cache_creation") or {}
            w5 = int(split.get("ephemeral_5m_input_tokens") or 0)
            w1 = int(split.get("ephemeral_1h_input_tokens") or 0)
            if created and w5 + w1 != created:
                result.warnings.append(f"{mid}: no 5m/1h split for cache writes; priced as 5m")
                w5, w1 = created, 0
            attempt = UsageAttempt(
                model=am.model_id,
                uncached=int(a.get("input_tokens") or 0),
                write_5m=w5,
                write_1h=w1,
                read=int(a.get("cache_read_input_tokens") or 0),
                output=int(a.get("output_tokens") or 0),
                thinking=int((a.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
                web_searches=searches,
                fast=attempt_fast and am.fast_input is not None,
                geo_us=attempt_geo_us,
                batch=attempt_batch,
                cost={},
                platform=result.platform,
                endpoint=result.endpoint,
            )
            attempt.cost = price_usage(
                am,
                uncached=attempt.uncached,
                write_5m=attempt.write_5m,
                write_1h=attempt.write_1h,
                read=attempt.read,
                output=attempt.output,
                web_searches=attempt.web_searches,
                fast=attempt.fast,
                geo_us=attempt.geo_us,
                batch=attempt.batch,
                platform=attempt.platform,
                endpoint=attempt.endpoint,
            )
            row.attempts.append(attempt)
            row.cost = {k: row.cost[k] + attempt.cost[k] for k in row.cost}
            for attr in (
                "uncached",
                "write_5m",
                "write_1h",
                "read",
                "output",
                "thinking",
                "web_searches",
            ):
                setattr(row, attr, getattr(row, attr) + getattr(attempt, attr))
            if am.model_id in LONG_CONTEXT_PREMIUM_MODELS and attempt.total_input > 200_000:
                result.warnings.append(
                    f"{mid}: {attempt.total_input:,} input tokens on {am.name}; "
                    "the 1M-context beta "
                    "on this model carried a >200k premium that the current pricing page no "
                    "longer lists, so this attempt may be under-priced"
                )
        if row.attempts:
            if len(row.attempts) == 1 and row.complete:
                attempt = row.attempts[0]
                row.model = attempt.model
                row.fast, row.geo_us, row.batch = attempt.fast, attempt.geo_us, attempt.batch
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
    if not its:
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
        # Iterations are authoritative even with one entry. The top-level
        # final-attempt fields may fill omitted fields, but must not be added
        # to counters already present on the iteration.
        usage = {k: v for k, v in u.items() if k != "iterations"} if final else {}
        usage.update(it)
        billed.append((it.get("model") or model_id, usage))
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
        # Aggregated fallback usage has multiple model-specific cache scopes;
        # one prefix and one model cannot explain its miss penalty.
        if len(r.attempts) > 1 or not r.complete:
            prev = None
            continue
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
