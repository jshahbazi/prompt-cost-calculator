"""Plain-text and JSON rendering for simulator and transcript results."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from typing import Any

from .pricing import (
    BEDROCK_PRICING_AS_OF,
    OPENAI_PRICING_AS_OF,
    PRICING_AS_OF,
    VERTEX_PRICING_AS_OF,
    pricing_source,
)
from .sim import PolicyComparison, Settings, SimResult, _fmt_secs, unit_rates
from .transcript import TranscriptResult


def usd(x: float) -> str:
    if x == 0:
        return "$0"
    if abs(x) < 0.01:
        return f"${x:.5f}"
    return f"${x:,.4f}"


def _table(headers: list[str], rows: list[list[str]], right: set[int]) -> str:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]

    def fmt(cells: list[str]) -> str:
        return "  ".join(
            c.rjust(w) if i in right else c.ljust(w)
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        )

    return "\n".join([fmt(headers), fmt(["-" * w for w in widths]), *(fmt(r) for r in rows)])


def _when(ts: float) -> str:
    return f"{datetime.fromtimestamp(ts):%m-%d %H:%M:%S}"


def _source(platform: str) -> str:
    date = {
        "anthropic": PRICING_AS_OF,
        "vertex": VERTEX_PRICING_AS_OF,
        "openai": OPENAI_PRICING_AS_OF,
        "bedrock": BEDROCK_PRICING_AS_OF,
    }[platform]
    return f"{pricing_source(platform)} (as of {date})"


def _rates(settings: Settings) -> str:
    r = unit_rates(settings.model, settings)
    where = {
        "anthropic": "Claude API",
        "openai": "OpenAI API",
        "vertex": f"Vertex {settings.endpoint}",
        "bedrock": f"Bedrock {settings.region}/{settings.endpoint}",
    }[settings.platform]
    return (
        f"{settings.model.name} on {where}: "
        + "  ".join(f"{k} {'-' if v is None else f'${v:.4g}'}" for k, v in r.items())
        + "  (per MTok, modifiers applied; short-context tier)"
    )


def render_sim(
    result: SimResult,
    what_if: dict[str, float] | None,
    token_backend: str,
    prefix_labels: list[tuple[str, int]],
    what_if_details: dict[str, PolicyComparison] | None = None,
) -> str:
    s = result.settings
    out = [f"Pricing: {_source(s.platform)}", _rates(s)]
    mods = [f"caching={s.caching}"]
    if s.caching != "none":
        mods.insert(0, f"TTL {s.ttl}")
    if s.platform == "vertex":
        mods.append(f"Vertex endpoint {s.endpoint}")
    elif s.platform == "bedrock":
        mods.append(f"Bedrock source region {s.region}, route {s.endpoint}")
    if s.batch:
        mods.append(
            "batch published rates" if s.platform in {"openai", "bedrock"} else "batch 0.5x"
        )
    if s.geo_us:
        mods.append("inference_geo=us 1.1x")
    if s.fast:
        mods.append("fast mode")
    out.append("Settings: " + ", ".join(mods))
    out.append(f"Tokens: {token_backend}")
    if prefix_labels:
        out.append("\nStable context (cached prefix):")
        for label, n in prefix_labels:
            out.append(f"  {label:<40} {n:>10,} tok")

    rows = []
    for r in result.rows:
        rows.append(
            [
                r.label + ("" if r.counted else " (warm-up, excluded)"),
                "-" if r.gap is None else _fmt_secs(r.gap),
                _fmt_secs(r.duration) if r.duration else "-",
                f"{r.total_input:,}",
                f"{r.uncached:,}",
                f"{r.cache_write:,}",
                f"{r.cache_read:,}",
                f"{r.output:,}",
                usd(r.cost["total"]),
                r.cache_event,
            ]
        )
    out.append("")
    out.append(
        _table(
            [
                "request",
                "gap",
                "took",
                "input",
                "uncached",
                "cache-wr",
                "cache-rd",
                "output",
                "cost",
                "cache",
            ],
            rows,
            right={1, 2, 3, 4, 5, 6, 7, 8},
        )
    )
    out.append("")
    out.append(
        _breakdown(
            {
                k: result.total(k)
                for k in ("input", "cache_write", "cache_read", "output", "web_search", "total")
            }
        )
    )
    thinking = result.tokens("thinking")
    if thinking:
        out.append(f"  (output includes {thinking:,} thinking tokens)")
    if what_if:
        out.append("\nSame traffic under other policies:")
        actual = result.total("total")
        for name, total in what_if.items():
            delta = total - actual
            out.append(
                f"  {name:<18} {usd(total):>12}   ({'+' if delta >= 0 else '-'}{usd(abs(delta))})"
            )
            detail = (what_if_details or {}).get(name)
            if detail is not None:
                if detail.cold_cache_total is not None:
                    out.append(f"    Every request misses cache: {usd(detail.cold_cache_total)}")
                out.extend(f"    - {warning}" for warning in dict.fromkeys(detail.warnings))
    notes = list(s.model.notes) + result.warnings
    if notes:
        out.append("\nNotes:")
        out.extend(f"  - {n}" for n in dict.fromkeys(notes))
    return "\n".join(out)


def _breakdown(parts: dict[str, float]) -> str:
    lines = ["Cost breakdown:"]
    for k in ("input", "cache_write", "cache_read", "output", "web_search"):
        if parts.get(k):
            lines.append(f"  {k.replace('_', ' '):<14} {usd(parts[k]):>12}")
    lines.append(f"  {'TOTAL':<14} {usd(parts['total']):>12}")
    return "\n".join(lines)


def _claude_code_check(result: TranscriptResult) -> dict[str, Any] | None:
    """Claude Code's own totals from the result record, set against the calculator's."""
    reported = result.reported
    if reported is None:
        return None
    diff = pct = None
    if reported.total_cost_usd is not None:
        diff = result.total("total") - reported.total_cost_usd
        pct = diff / reported.total_cost_usd * 100 if reported.total_cost_usd else None
    return {
        "total_cost_usd": reported.total_cost_usd,
        "num_turns": reported.num_turns,
        "duration_ms": reported.duration_ms,
        "difference": diff,
        "difference_pct": pct,
    }


def render_transcript(result: TranscriptResult, per_request: bool, top: int = 5) -> str:
    rows = result.rows
    out = [
        f"Pricing: {_source(result.platform)}"
        + (f", endpoint {result.endpoint}" if result.platform == "vertex" else "")
        + (f", {result.region}/{result.endpoint}" if result.platform == "bedrock" else "")
        + "; costs are list price "
        "(a Claude subscription does not bill these)"
    ]
    out.append(
        "Files: "
        + ", ".join(str(f) for f in result.files[:1])
        + (f" + {len(result.files) - 1} subagent transcript(s)" if len(result.files) > 1 else "")
    )
    if not result.complete:
        out.append("Status: INCOMPLETE; totals cover priced attempts only.")
    if not result.priced_rows:
        out.append(
            "No billable assistant attempts could be priced."
            if not result.complete
            else "No billable assistant messages found."
        )
        out.extend(_transcript_notes(result))
        return "\n".join(out)
    if rows:
        t0, t1 = rows[0].timestamp, rows[-1].timestamp
        out.append(
            f"Span: {datetime.fromtimestamp(t0):%Y-%m-%d %H:%M} -> "
            f"{datetime.fromtimestamp(t1):%Y-%m-%d %H:%M} ({_fmt_secs(t1 - t0)}), "
            f"{len(rows)} API requests"
        )

    by: dict[tuple[str, str], list[Any]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0.0])
    for r in result.priced_rows:
        for a in r.priced_attempts:
            stream = r.stream if r.stream == "main" or r.reconciled else "subagents"
            agg = by[(stream, a.model)]
            attempts = 0 if r.reconciled else 1
            for i, v in enumerate(
                (attempts, a.uncached, a.write_5m + a.write_1h, a.read, a.output, a.thinking)
            ):
                agg[i] += v
            agg[6] += a.cost["total"]
    table = [
        [stream, model, f"{a[0]}", f"{a[1]:,}", f"{a[2]:,}", f"{a[3]:,}", f"{a[4]:,}", usd(a[6])]
        for (stream, model), a in sorted(by.items())
    ]
    out.append("")
    out.append(
        _table(
            ["stream", "model", "attempts", "uncached", "cache-wr", "cache-rd", "output", "cost"],
            table,
            right={2, 3, 4, 5, 6, 7},
        )
    )
    out.append("")
    out.append(
        _breakdown(
            {
                k: result.total(k)
                for k in ("input", "cache_write", "cache_read", "output", "web_search", "total")
            }
        )
    )
    w5, w1 = result.tokens("write_5m"), result.tokens("write_1h")
    out.append(
        f"  cache writes: {w5:,} tok @5m, {w1:,} tok @1h; "
        f"thinking: {result.tokens('thinking'):,} of {result.tokens('output'):,} output tok"
    )
    check = _claude_code_check(result)
    if check and check["total_cost_usd"] is not None:
        line = (
            f"  Claude Code's own total_cost_usd: {usd(check['total_cost_usd'])} "
            f"vs calculator {usd(result.total('total'))}"
        )
        if check["difference_pct"] is not None:
            line += f" ({check['difference_pct']:+.2f}%)"
        if result.platform != "anthropic":
            line += "; Claude Code prices at Claude API list"
        out.append(line)

    total_in = sum(r.total_input for r in result.priced_rows)
    hit = result.tokens("read") / total_in if total_in else 0
    nocache = result.uncached_equivalent()
    out.append(f"\nCache hit rate: {hit:.1%} of {total_in:,} input tokens")
    out.append(
        f"Without caching this session would cost {usd(nocache)} "
        f"(caching saved {usd(nocache - result.total('total'))})"
    )

    misses = [r for r in rows if r.cache_note]
    if misses:
        penalty = sum(r.miss_penalty for r in misses)
        out.append(f"\nCache misses: {len(misses)} (re-write premium {usd(penalty)})")
        for r in misses[:10]:
            out.append(
                f"  {_when(r.timestamp)}  {r.stream:<24} "
                f"{r.write_5m + r.write_1h:>9,} tok written  {usd(r.miss_penalty):>10}  "
                f"{r.cache_note}"
            )
        if len(misses) > 10:
            out.append(f"  ... {len(misses) - 10} more")

    ranked = sorted(rows, key=lambda r: r.cost["total"], reverse=True)[:top]
    if ranked:
        out.append(f"\nMost expensive {len(ranked)} requests:")
        for r in ranked:
            out.append(
                f"  {_when(r.timestamp)}  {r.stream:<24} {usd(r.cost['total']):>10}  "
                f"in {r.total_input:,} (rd {r.read:,} / wr {r.write_5m + r.write_1h:,}) "
                f"out {r.output:,}"
            )

    if per_request:
        table = [
            [
                _when(r.timestamp),
                r.stream,
                "-" if r.gap is None else _fmt_secs(r.gap),
                f"{r.uncached:,}",
                f"{r.write_5m + r.write_1h:,}",
                f"{r.read:,}",
                f"{r.output:,}",
                usd(r.cost["total"]),
                r.cache_note,
            ]
            for r in rows
        ]
        out.append("")
        out.append(
            _table(
                [
                    "time",
                    "stream",
                    "gap",
                    "uncached",
                    "cache-wr",
                    "cache-rd",
                    "output",
                    "cost",
                    "note",
                ],
                table,
                right={2, 3, 4, 5, 6, 7},
            )
        )
    out.extend(_transcript_notes(result))
    return "\n".join(out)


def _transcript_notes(result: TranscriptResult) -> list[str]:
    notes = []
    if result.skipped:
        notes.append(
            "\nSkipped attempts: "
            + ", ".join(f"{k} x{v}" for k, v in result.skipped.items())
        )
    notes.extend(f"  - {w}" for w in dict.fromkeys(result.warnings))
    return notes


def sim_json(
    result: SimResult,
    what_if: dict[str, float] | None,
    exact: bool,
    what_if_details: dict[str, PolicyComparison] | None = None,
    token_provenance: list[str] | None = None,
) -> dict[str, Any]:
    s = result.settings
    return {
        "pricing_source": _source(s.platform),
        "model": s.model.model_id,
        "settings": {
            "platform": s.platform,
            "endpoint": s.endpoint,
            "region": s.region,
            "ttl": s.ttl,
            "caching": s.caching,
            "batch": s.batch,
            "inference_geo": "us" if s.geo_us else "global",
            "fast": s.fast,
        },
        "exact_tokens": exact,
        "token_provenance": token_provenance or [],
        "requests": [asdict(r) for r in result.rows],
        "totals": {
            k: result.total(k)
            for k in ("input", "cache_write", "cache_read", "output", "web_search", "total")
        },
        "what_if": what_if,
        "what_if_details": (
            None
            if what_if_details is None
            else {name: asdict(detail) for name, detail in what_if_details.items()}
        ),
        "warnings": result.warnings,
    }


def transcript_json(result: TranscriptResult) -> dict[str, Any]:
    return {
        "pricing_source": _source(result.platform),
        "platform": result.platform,
        "endpoint": result.endpoint,
        "region": result.region,
        "status": result.status,
        "complete": result.complete,
        "files": [str(f) for f in result.files],
        "requests": [asdict(r) for r in result.rows],
        "reconciliation": [asdict(r) for r in result.reconciliation],
        "totals": {
            k: result.total(k)
            for k in ("input", "cache_write", "cache_read", "output", "web_search", "total")
        },
        "claude_code": _claude_code_check(result),
        "uncached_equivalent": result.uncached_equivalent(),
        "cache_miss_penalty": sum(r.miss_penalty for r in result.rows),
        "skipped": result.skipped,
        "warnings": list(dict.fromkeys(result.warnings)),
    }


def render_usage(result: dict[str, Any]) -> str:
    out = [
        f"Pricing: {_source(result['platform'])}",
        f"Recorded usage on {result['platform']} ({result['endpoint']}, {result['region']})",
        f"Status: {result['status']}",
    ]
    rows = []
    for request in result["requests"]:
        t = request["tokens"]
        rows.append(
            [
                request["model"],
                f"{t['input']:,}",
                f"{t['cache_read']:,}",
                f"{t['cache_write']:,}",
                f"{t['output']:,}",
                usd(request["cost"]["total"]),
            ]
        )
    out.append(
        _table(
            ["model", "input", "cache-read", "cache-write", "output", "cost"],
            rows,
            right={1, 2, 3, 4, 5},
        )
    )
    out.append(_breakdown(result["cost"]))
    out.extend(f"  - {warning}" for warning in dict.fromkeys(result["warnings"]))
    return "\n".join(out)
