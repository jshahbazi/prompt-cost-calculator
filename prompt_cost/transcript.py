"""Price recorded Claude Code usage at a selected list-rate snapshot.

Every assistant message in a Claude Code transcript carries the provider's own
``usage`` block (uncached input, cache writes split by 5m/1h TTL, cache reads,
output, thinking, server-tool counts, speed, inference_geo). Pricing those
fields avoids token estimation. Unpriced billable attempts make coverage
incomplete; warnings record missing TTL details and other pricing assumptions.
The result is a list-price calculation, not a subscription invoice.

A streamed message is written as several JSONL lines sharing one message id;
they are collapsed to one request. Subagent transcripts live next to the
session file under ``<session-id>/subagents/``.

claude-code-action saves a session as ``claude-execution-output.json``: one JSON
array of stream-json messages that ends in a ``result`` record. Its assistant
``usage`` blocks are mid-stream snapshots -- input and cache fields are final but
``output_tokens`` is not -- so output is reconciled to the ``result`` record's
per-model totals (see ``_reconcile``).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .pricing import (
    ANTHROPIC_BILLED_REFUSAL_CATEGORIES,
    TTL_SECONDS,
    ModelPrice,
    platform_problems,
    resolve_model,
)
from .sim import price_usage

PROJECTS_DIR = Path.home() / ".claude" / "projects"
# Models whose 1M-context beta billed a premium above 200k input tokens; the
# current pricing page only states that Claude 4.6+ has no such premium.
LONG_CONTEXT_PREMIUM_MODELS = {"claude-sonnet-4-5", "claude-sonnet-4-0"}
# Streams of the rows priced from a ``result`` record instead of recorded requests.
RECONCILIATION_STREAMS = ("reconciliation", "side-calls")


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
    region: str = "us-east-1"

    @property
    def total_input(self) -> int:
        return self.uncached + self.write_5m + self.write_1h + self.read


@dataclass
class UsageRow:
    stream: str  # "main", a subagent name, or one of RECONCILIATION_STREAMS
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
    region: str = "us-east-1"

    @property
    def total_input(self) -> int:
        return self.uncached + self.write_5m + self.write_1h + self.read

    @property
    def priced_attempts(self) -> list[UsageAttempt | UsageRow]:
        """Also support callers constructing a legacy single-attempt row."""
        return [*self.attempts] if self.attempts else [self]

    @property
    def reconciled(self) -> bool:
        """Priced from the result record's totals, not recorded as a request."""
        return self.stream in RECONCILIATION_STREAMS


@dataclass
class ReportedTotals:
    """What Claude Code's own ``result`` record says about the session."""

    total_cost_usd: float | None
    num_turns: int | None
    duration_ms: int | None


@dataclass
class TranscriptResult:
    files: list[Path]
    rows: list[UsageRow]
    skipped: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    platform: str = "anthropic"
    endpoint: str = "global"
    region: str = "us-east-1"
    # Rows priced from the result record's totals; recorded requests stay in ``rows``.
    reconciliation: list[UsageRow] = field(default_factory=list)
    reported: ReportedTotals | None = None

    @property
    def priced_rows(self) -> list[UsageRow]:
        return self.rows + self.reconciliation

    @property
    def complete(self) -> bool:
        """Whether every reported billable attempt could be priced."""
        return not self.skipped

    @property
    def status(self) -> str:
        return "complete" if self.complete else "incomplete"

    def total(self, key: str) -> float:
        return sum(r.cost[key] for r in self.priced_rows)

    def tokens(self, attr: str) -> int:
        return sum(getattr(r, attr) for r in self.priced_rows)

    def uncached_equivalent(self) -> float:
        """What the same requests would cost with no prompt caching."""
        total = 0.0
        for r in self.priced_rows:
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
                    region=a.region,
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


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Records of a JSONL file, or of a JSON array of messages (claude-execution-output.json)."""
    text = path.read_text(errors="replace")
    if text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            return [d for d in data if isinstance(d, dict)]
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            records.append(d)
    return records


def _read_stream(
    records: list[dict[str, Any]], stream: str, result: TranscriptResult
) -> list[UsageRow]:
    by_id: dict[str, tuple[float, dict[str, Any], str, bool, dict[str, Any]]] = {}
    for d in records:
        if d.get("type") != "assistant":
            continue
        msg = d.get("message") or {}
        usage = msg.get("usage")
        if not usage:
            continue
        mid: Any = msg.get("id") or d.get("requestId") or d.get("uuid")
        ts = _ts(d["timestamp"]) if d.get("timestamp") else 0.0
        side = bool(d.get("isSidechain")) and stream == "main"
        stop_metadata = {key: msg[key] for key in ("stop_reason", "stop_details") if key in msg}
        prev = by_id.get(mid)
        if prev is None:
            by_id[mid] = (ts, usage, msg.get("model", ""), side, stop_metadata)
        else:
            # Usage counters are cumulative. A partial later snapshot can omit
            # cache TTLs or iterations even when it has a larger output count.
            next_model = msg.get("model") or prev[2]
            previous_usage = prev[1]
            previous_stop_metadata = prev[4]
            if _model_key(next_model) != _model_key(prev[2]):
                # Top-level usage belongs to the currently reported model,
                # not to the earlier fallback attempt. Keep only the explicit
                # attempt records when switching that cumulative scope.
                previous_attempts = [
                    {**attempt, "model": attempt.get("model") or prev[2]}
                    for attempt in previous_usage.get("iterations") or []
                ]
                previous_usage = {"iterations": previous_attempts}
                previous_stop_metadata = {}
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
                {**previous_stop_metadata, **stop_metadata},
            )

    rows = []
    for mid, (ts, u, model_id, side, stop_metadata) in by_id.items():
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
            region=result.region,
        )
        previously_skipped = sum(result.skipped.values())
        for attempt_model_id, a in _billed_attempts(u, model_id, mid, result, stop_metadata):
            try:
                am = resolve_model(attempt_model_id)
            except KeyError:
                if _has_billable_usage(a):
                    key = attempt_model_id or "<none>"
                    result.skipped[key] = result.skipped.get(key, 0) + 1
                    result.warnings.append(f"{mid}: billable attempt on unpriced model {key}")
                    row.complete = False
                continue
            if am.provider != "anthropic":
                if _has_billable_usage(a):
                    result.skipped[am.model_id] = result.skipped.get(am.model_id, 0) + 1
                    row.complete = False
                    result.warnings.append(
                        f"{mid}: transcript expects Claude usage; "
                        f"use the usage command for {am.name}"
                    )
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
                region=result.region,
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
                region=result.region,
            )
            try:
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
                    region=attempt.region,
                )
            except ValueError as exc:
                if _has_billable_usage(a):
                    result.skipped[am.model_id] = result.skipped.get(am.model_id, 0) + 1
                    row.complete = False
                    result.warnings.append(f"{mid}: {exc}")
                continue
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
        row.complete = row.complete and sum(result.skipped.values()) == previously_skipped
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
    u: dict[str, Any],
    model_id: str,
    mid: str,
    result: TranscriptResult,
    stop_metadata: dict[str, Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """(model, usage) for each billed attempt behind one message.

    Iterations cover model fallbacks and ordinary server-tool loops. Output-
    producing attempts bill input and output. Pre-output refusals bill only
    the published categories; missing refusal metadata makes coverage partial.
    """
    its = u.get("iterations") or [u]
    legacy_final_counters = (
        all("type" not in it for it in its)
        and (
            len(its) == 1
            or len({_model_key(it.get("model") or model_id) for it in its}) > 1
        )
    )
    attempts: list[tuple[str, dict[str, Any]]] = []
    for i, it in enumerate(its):
        final = i == len(its) - 1
        # Iterations are authoritative even with one entry. The top-level
        # final-attempt fields may fill omitted fields, but must not be added
        # to counters already present on the iteration.
        usage = (
            {
                k: v
                for k, v in u.items()
                if k != "iterations"
                and (legacy_final_counters or k in {"speed", "inference_geo", "service_tier"})
            }
            if final
            else {}
        )
        usage.update(it)
        if final:
            usage = {**(stop_metadata or {}), **usage}
            # Server-tool totals are published outside the iteration token
            # counters. Preserve them once without repeating earlier loop use.
            tools = u.get("server_tool_use")
            if "server_tool_use" not in usage and isinstance(tools, dict):
                fallback = any(entry.get("type") == "fallback_message" for entry in its)
                usage["server_tool_use"] = {
                    name: (
                        int(count or 0)
                        if fallback
                        else max(
                            0,
                            int(count or 0)
                            - sum(
                                int((entry.get("server_tool_use") or {}).get(name) or 0)
                                for entry in its[:-1]
                            ),
                        )
                    )
                    for name, count in tools.items()
                }
        missing_counters = {"input_tokens", "output_tokens"} - usage.keys()
        if not legacy_final_counters and missing_counters:
            key = _model_key(it.get("model") or model_id) or "<none>"
            result.skipped[key] = result.skipped.get(key, 0) + 1
            result.warnings.append(
                f"{mid}: {key} iteration is missing {', '.join(sorted(missing_counters))}; "
                "aggregate top-level counters cannot supply an individual iteration"
            )
            continue
        attempts.append((it.get("model") or model_id, usage))

    if not attempts:
        return []

    # Zero-output tool-loop iterations remain billed if their model group
    # produced output. Only a wholly declined earlier model group is ambiguous.
    output_groups: dict[int, bool] = {}
    group_indices: list[int] = []
    group = -1
    previous_model = None
    for attempt_model_id, usage in attempts:
        key = _model_key(attempt_model_id)
        if key != previous_model:
            group += 1
        previous_model = key
        group_indices.append(group)
        output_groups[group] = output_groups.get(group, False) or bool(usage.get("output_tokens"))

    billed: list[tuple[str, dict[str, Any]]] = []
    final_model = _model_key(its[-1].get("model") or model_id)

    def retain(attempt_model_id: str, usage: dict[str, Any]) -> None:
        # Fallback entries can override speed. The terminal usage.speed cannot
        # establish the speed of an earlier fast-capable model.
        earlier_model = (
            _model_key(attempt_model_id) != final_model
            and usage.get("type") in {None, "message", "fallback_message"}
        )
        if earlier_model and usage.get("speed") is None:
            try:
                model = resolve_model(attempt_model_id)
            except KeyError:
                pass  # The normal unpriced-model path handles this attempt.
            else:
                if result.platform == "anthropic" and model.fast_input is not None:
                    key = model.model_id
                    result.skipped[key] = result.skipped.get(key, 0) + 1
                    result.warnings.append(
                        f"{mid}: {key} fallback attempt does not report its speed; "
                        "the final attempt's speed cannot price this earlier attempt"
                    )
                    return
        billed.append((attempt_model_id, usage))

    for i, (attempt_model_id, usage) in enumerate(attempts):
        if usage.get("output_tokens"):
            retain(attempt_model_id, usage)
            continue
        raw_details = usage.get("stop_details")
        details = raw_details if isinstance(raw_details, dict) else {}
        refused = usage.get("stop_reason") == "refusal" or details.get("type") == "refusal"
        category_present = "category" in details and (
            isinstance(details["category"], str) or details["category"] is None
        )
        earlier_decline = (
            usage.get("type") in {None, "message", "fallback_message"}
            and _model_key(attempt_model_id) != final_model
            and not output_groups[group_indices[i]]
        )
        if refused or earlier_decline:
            if category_present:
                if details["category"] in ANTHROPIC_BILLED_REFUSAL_CATEGORIES:
                    retain(attempt_model_id, usage)
                continue
            if _has_billable_usage(usage):
                key = _model_key(attempt_model_id) or "<none>"
                result.skipped[key] = result.skipped.get(key, 0) + 1
                result.warnings.append(
                    f"{mid}: {key} refused before output but its refusal category is missing; "
                    "this attempt cannot be classified as billed or free and is excluded"
                )
            continue
        retain(attempt_model_id, usage)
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
                        region=row.region,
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


# Per-model counters in a result record's ``modelUsage`` that get priced.
_MODEL_USAGE_FIELDS = (
    "inputTokens",
    "outputTokens",
    "cacheReadInputTokens",
    "cacheCreationInputTokens",
    "thinkingTokens",
    "webSearchRequests",
)


def _reconcile(result: TranscriptResult, final: dict[str, Any]) -> None:
    """Bring a stream-json session up to the totals in its ``result`` record.

    The assistant ``usage`` blocks in these files are mid-stream snapshots:
    input and cache fields are final, ``output_tokens`` is whatever had streamed
    when the block was written. ``modelUsage`` has the real per-model totals,
    side-call models included. Recorded requests keep their input as recorded
    (``modelUsage`` has no 5m/1h cache-write split); each model's output
    shortfall becomes one ``reconciliation`` row, and models that never appear
    as assistant records are priced from their totals as ``side-calls``.
    """
    cost = final.get("total_cost_usd")
    result.reported = ReportedTotals(
        total_cost_usd=float(cost) if cost is not None else None,
        num_turns=final.get("num_turns"),
        duration_ms=final.get("duration_ms"),
    )
    model_usage = final.get("modelUsage") or {}
    if not model_usage:
        result.warnings.append(
            "result record has no modelUsage: per-request output figures are mid-stream "
            "snapshots and could not be reconciled"
        )
        return
    usage = final.get("usage") or {}
    fast = usage.get("speed") == "fast"
    geo_us = usage.get("inference_geo") == "us"
    batch = usage.get("service_tier") == "batch"

    # modelUsage is keyed by Claude Code's spelling of the model (dated ids,
    # "[1m]"); fold the spellings of one price entry together.
    totals: dict[str, tuple[ModelPrice, Counter[str]]] = {}
    for key, mu in model_usage.items():
        try:
            model = resolve_model(key)
        except KeyError:
            result.warnings.append(f"result record: modelUsage lists unpriced model {key}")
            if any(int(mu.get(name) or 0) > 0 for name in _MODEL_USAGE_FIELDS):
                result.skipped.setdefault(key, 1)
            continue
        if model.provider != "anthropic":
            result.warnings.append(f"result record: use usage to price {model.name}")
            if any(int(mu.get(name) or 0) > 0 for name in _MODEL_USAGE_FIELDS):
                result.skipped.setdefault(key, 1)
            continue
        tally = totals.setdefault(model.model_id, (model, Counter()))[1]
        for name in _MODEL_USAGE_FIELDS:
            tally[name] += int(mu.get(name) or 0)

    recorded = behind = 0  # output tokens, over the models that have recorded requests
    for model_id, (model, c) in totals.items():
        mine = [
            attempt
            for row in result.rows
            for attempt in row.priced_attempts
            if attempt.model == model_id
        ]
        if mine:
            # Recorded input is right; what streamed after each snapshot is missing.
            uncached = write_5m = read = 0
            recorded_out = sum(r.output for r in mine)
            output = c["outputTokens"] - recorded_out
            if output < 0:
                result.warnings.append(
                    f"{model_id}: recorded output ({recorded_out:,} tok) exceeds the result "
                    f"record's ({c['outputTokens']:,}); left as recorded"
                )
                output = 0
            recorded += recorded_out
            behind += output
            thinking = max(0, c["thinkingTokens"] - sum(r.thinking for r in mine))
            searches = max(0, c["webSearchRequests"] - sum(r.web_searches for r in mine))
            stream = "reconciliation"
        else:
            uncached = c["inputTokens"]
            write_5m = c["cacheCreationInputTokens"]
            read = c["cacheReadInputTokens"]
            output = c["outputTokens"]
            thinking = c["thinkingTokens"]
            searches = c["webSearchRequests"]
            stream = "side-calls"
            if write_5m:
                result.warnings.append(
                    f"{model_id}: modelUsage has no 5m/1h split for cache writes; priced as 5m"
                )
        if not (uncached or write_5m or read or output or searches):
            continue
        errors, notes = platform_problems(
            model,
            result.platform,
            result.endpoint,
            batch=batch,
            web_searches=searches,
            region=result.region,
        )
        result.warnings.extend(errors + notes)
        if errors:
            result.skipped.setdefault(model_id, 1)
            continue
        try:
            cost_parts = price_usage(
                model,
                uncached=uncached,
                write_5m=write_5m,
                read=read,
                output=output,
                web_searches=searches,
                fast=fast and model.fast_input is not None,
                geo_us=geo_us,
                batch=batch,
                platform=result.platform,
                endpoint=result.endpoint,
                region=result.region,
            )
        except ValueError as exc:
            result.warnings.append(f"{model_id}: result record: {exc}")
            result.skipped.setdefault(model_id, 1)
            continue
        result.reconciliation.append(
            UsageRow(
                stream=stream,
                message_id=f"result:{model_id}",
                model=model_id,
                timestamp=0.0,
                uncached=uncached,
                write_5m=write_5m,
                write_1h=0,
                read=read,
                output=output,
                thinking=thinking,
                web_searches=searches,
                fast=fast,
                geo_us=geo_us,
                batch=batch,
                cost=cost_parts,
                platform=result.platform,
                endpoint=result.endpoint,
                region=result.region,
            )
        )

    if behind:
        result.warnings.append(
            "per-request output figures in this file are mid-stream snapshots (they add up to "
            f"{recorded:,} output tokens; the result record has {recorded + behind:,}); the "
            "difference is priced as a reconciliation row"
        )
    bases = {
        str(mu["costBasis"])
        for mu in model_usage.values()
        if mu.get("costBasis") not in (None, "list")
    }
    if bases:
        result.warnings.append(
            f"result record costBasis is {', '.join(sorted(bases))}, not list price; "
            "its total_cost_usd is not comparable"
        )


def load_transcript(
    path: Path,
    include_subagents: bool = True,
    platform: str = "anthropic",
    endpoint: str = "global",
    region: str = "us-east-1",
) -> TranscriptResult:
    """Price a session. Transcripts do not record which platform served them,
    so ``platform``/``endpoint`` say whose price list to apply."""
    result = TranscriptResult(
        files=[path], rows=[], platform=platform, endpoint=endpoint, region=region
    )
    records = _read_records(path)
    result.rows += _read_stream(records, "main", result)
    sub_dir = path.with_suffix("") / "subagents"
    if include_subagents and sub_dir.is_dir():
        for f in sorted(sub_dir.glob("*.jsonl")):
            result.files.append(f)
            result.rows += _read_stream(_read_records(f), f.stem, result)
    result.rows.sort(key=lambda r: r.timestamp)
    # The last result record has the session's cumulative totals.
    final = next((d for d in reversed(records) if d.get("type") == "result"), None)
    if final is not None:
        _reconcile(result, final)
    return result
