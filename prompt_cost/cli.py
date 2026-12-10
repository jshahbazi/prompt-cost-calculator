"""prompt-cost: recorded usage and request cost estimates, caching included.

estimate    one request built from files/flags (prompt, CLAUDE.md, tools, output, timing)
session     a timed multi-request scenario file (YAML/JSON) with cache expiry
transcript  price a real Claude Code session's recorded billing attempts
usage       price JSON/JSONL response usage from a supported API
models      the price table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import report
from .pricing import (
    PLATFORMS,
    cache_policy,
    long_context_cutoff,
    platform_models,
)
from .scenario import Loaded, load, load_file, parse_duration
from .sim import Settings, policy_comparisons, simulate, unit_rates
from .transcript import find_transcript, load_transcript
from .usage import load_usage


def _source(value: str | None) -> Any:
    """'-' = stdin, an existing path = that file, anything else = literal text."""
    if value is None:
        return None
    if value == "-":
        return sys.stdin.read()
    if Path(value).expanduser().is_file():
        return {"file": str(Path(value).expanduser().resolve())}
    return value


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", help="model id (default depends on platform)")
    p.add_argument("--ttl", choices=["5m", "30m", "1h"], help="provider-supported cache TTL")
    p.add_argument(
        "--caching",
        choices=["auto", "system", "tail", "none"],
        help="auto = breakpoint after stable context + last block (default)",
    )
    p.add_argument("--batch", action="store_true", default=None, help="published Batch API rates")
    p.add_argument(
        "--geo",
        choices=["global", "us"],
        dest="inference_geo",
        help="inference_geo; us = 1.1x on 4.6+ models",
    )
    p.add_argument(
        "--fast",
        action="store_const",
        const="fast",
        dest="speed",
        help="fast mode where published for the selected model/platform",
    )
    p.add_argument(
        "--tokenizer",
        choices=["auto", "api", "vertex", "estimate"],
        help="auto = Claude API/Vertex where configured; OpenAI and Bedrock use local estimates",
    )
    _platform_args(p)
    p.add_argument(
        "--vertex-project",
        help="GCP project for Vertex count_tokens (default $ANTHROPIC_VERTEX_PROJECT_ID)",
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--no-what-if", action="store_true", help="skip alternative-policy totals")


def _platform_args(p: argparse.ArgumentParser, defaults: bool = False) -> None:
    p.add_argument(
        "--platform",
        choices=list(PLATFORMS),
        default="anthropic" if defaults else None,
        help="provider price list (default anthropic)",
    )
    p.add_argument(
        "--endpoint",
        default="global" if defaults else None,
        help="Vertex endpoint, or Bedrock route: global, us, regional (model-dependent)",
    )
    p.add_argument(
        "--region",
        default="us-east-1" if defaults else None,
        help="Bedrock source region (default us-east-1)",
    )


def _overrides(a: argparse.Namespace) -> dict[str, Any]:
    return {
        k: getattr(a, k, None)
        for k in (
            "model",
            "ttl",
            "caching",
            "batch",
            "inference_geo",
            "speed",
            "tokenizer",
            "vertex_project",
            "platform",
            "endpoint",
            "region",
        )
    }


def _run_sim(loaded: Loaded, a: argparse.Namespace) -> int:
    result = simulate(loaded.prefix, loaded.requests, loaded.settings)
    details = (
        None
        if a.no_what_if
        else policy_comparisons(loaded.prefix, loaded.requests, loaded.settings)
    )
    alt = None if details is None else {name: value.total for name, value in details.items()}
    counter = loaded.counter
    if a.json:
        print(
            json.dumps(
                report.sim_json(result, alt, counter.exact, details, counter.provenance),
                indent=2,
                default=str,
            )
        )
    else:
        print(
            report.render_sim(
                result, alt, counter.backend, [(s.label, s.tokens) for s in loaded.prefix], details
            )
        )
    return 0


def cmd_estimate(a: argparse.Namespace) -> int:
    ctx: dict[str, Any] = {
        "system": _source(a.system),
        "claude_md": [_source(f) for f in a.claude_md] or None,
        "files": [_source(f) for f in a.attach] or None,
        "builtin_tools": a.builtin_tool,
    }
    if a.tools:
        ctx["tools"] = str(Path(a.tools).expanduser().resolve())
    req: dict[str, Any] = {
        "label": "prompt",
        "user": _source(a.prompt),
        "duration": a.duration,
        "thinking_tokens": a.thinking_tokens,
        "web_searches": a.web_searches,
    }
    if a.output is not None:
        req["output"] = _source(a.output)
    req["output_tokens"] = a.output_tokens or 0
    requests = [req]
    if a.prior_gap is not None:
        # A previous request with the same stable context, finished prior_gap
        # seconds before this one starts: it decides whether the context is
        # still warm in the cache.
        gap = parse_duration(a.prior_gap)
        requests = [
            {
                "label": "previous request",
                "at": -gap,
                "user": {"tokens": 1, "id": "prior"},
                "counted": False,
                "new_conversation": True,
            },
            {**req, "at": 0, "new_conversation": True},
        ]
    spec = {"context": ctx, "requests": requests}
    loaded = load(spec, Path.cwd(), _overrides(a))
    return _run_sim(loaded, a)


def cmd_session(a: argparse.Namespace) -> int:
    return _run_sim(load_file(Path(a.scenario), _overrides(a)), a)


def cmd_transcript(a: argparse.Namespace) -> int:
    if a.platform not in {"anthropic", "vertex", "bedrock"}:
        raise ValueError("transcript reads Claude Code logs; use usage for other APIs")
    path = find_transcript(a.ref)
    result = load_transcript(
        path,
        include_subagents=not a.no_subagents,
        platform=a.platform,
        endpoint=a.endpoint,
        region=a.region,
    )
    if a.json:
        print(json.dumps(report.transcript_json(result), indent=2, default=str))
    else:
        print(report.render_transcript(result, per_request=a.per_request, top=a.top))
    return 0 if result.complete else 2


def cmd_models(a: argparse.Namespace) -> int:
    print(f"{report._source(a.platform)}; endpoint {a.endpoint}; USD per million tokens\n")
    models = platform_models(a.platform, a.endpoint, a.region)
    rows = []
    for m in models:
        policy = cache_policy(m, a.platform)
        settings = Settings(m, platform=a.platform, endpoint=a.endpoint, region=a.region)
        cutoff = long_context_cutoff(m, a.platform)
        tiers = [("-", 0)]
        if cutoff is not None:
            threshold, inclusive = cutoff
            tiers = [
                (f"{'<' if inclusive else '<='} {threshold:,}", 0),
                (f"{'>=' if inclusive else '>'} {threshold:,}", threshold + int(not inclusive)),
            ]
        for label, total_input in tiers:
            r = unit_rates(m, settings, total_input=total_input)
            writes = r.get("cache-write", r.get("5m-write"))
            rates = (r["input"], writes, r.get("1h-write"), r["cache-read"], r["output"])
            rows.append(
                [
                    m.model_id,
                    label,
                    *(_format_rate(rate) for rate in rates),
                    f"{policy.min_cacheable:,}" if policy.simulated else "-",
                    "/".join(policy.ttls) if policy.simulated else "usage only",
                ]
            )
    headers = [
        "model",
        "prompt tokens",
        "input",
        "cache-write",
        "1h-write",
        "cache-read",
        "output",
        "min-cache",
        "cache TTL",
    ]
    print(report._table(headers, rows, right={2, 3, 4, 5, 6, 7}))
    print("\nStandard list rates. Model/route/tier checks apply.")
    return 0


def _format_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def cmd_usage(a: argparse.Namespace) -> int:
    result = load_usage(
        None if a.file == "-" else Path(a.file),
        model=a.model,
        platform=a.platform,
        endpoint=a.endpoint,
        region=a.region,
        batch=a.batch,
        fast=a.fast,
        ttl=a.ttl,
    )
    if a.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(report.render_usage(result))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="prompt-cost",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser(
        "estimate",
        help="cost one request from its parts",
        description="Text arguments accept a file path, '-' for stdin, or literal text.",
    )
    e.add_argument("--prompt", required=True, help="the user prompt")
    e.add_argument("--system", help="system prompt")
    e.add_argument(
        "--claude-md",
        action="append",
        default=[],
        metavar="FILE",
        help="AGENTS.md / CLAUDE.md (repeatable)",
    )
    e.add_argument(
        "--attach",
        action="append",
        default=[],
        metavar="FILE",
        help="other input files in the stable context (repeatable)",
    )
    e.add_argument("--tools", metavar="JSON", help="tool definitions (JSON list or {tools: [...]})")
    e.add_argument("--builtin-tool", action="append", default=[], choices=["bash", "text_editor"])
    e.add_argument("--output", help="the model's output text")
    e.add_argument("--output-tokens", type=int, help="output tokens (added to --output if both)")
    e.add_argument(
        "--thinking-tokens", type=int, default=0, help="thinking tokens (billed as output)"
    )
    e.add_argument("--duration", default="0", help="how long the request took, e.g. 45 or 1m30s")
    e.add_argument(
        "--prior-gap",
        help="time since the previous request with the same context finished (omit = cold cache)",
    )
    e.add_argument("--web-searches", type=int, default=0)
    _common(e)
    e.set_defaults(func=cmd_estimate)

    s = sub.add_parser("session", help="simulate a timed scenario file")
    s.add_argument("scenario", help="YAML/JSON scenario (see README.md)")
    _common(s)
    s.set_defaults(func=cmd_session)

    t = sub.add_parser("transcript", help="price recorded Claude Code usage")
    t.add_argument(
        "ref",
        nargs="?",
        default="latest",
        help=(
            "transcript path (JSONL, or claude-code-action's claude-execution-output.json), "
            "session id, or 'latest'"
        ),
    )
    t.add_argument("--no-subagents", action="store_true")
    t.add_argument("--per-request", action="store_true", help="list every API request")
    t.add_argument("--top", type=int, default=5)
    t.add_argument("--json", action="store_true")
    _platform_args(t, defaults=True)
    t.set_defaults(func=cmd_transcript)

    m = sub.add_parser("models", help="print the price table")
    _platform_args(m, defaults=True)
    m.set_defaults(func=cmd_models)

    u = sub.add_parser("usage", help="price recorded API response usage (JSON or JSONL)")
    u.add_argument("file", nargs="?", default="-", help="response/usage file, or '-' for stdin")
    u.add_argument("--model", help="required for bare usage counters without a model")
    u.add_argument("--ttl", choices=["5m", "30m", "1h"], help="TTL for unsplit Claude cache writes")
    u.add_argument("--batch", action="store_true")
    u.add_argument("--fast", action="store_true")
    u.add_argument("--json", action="store_true")
    _platform_args(u, defaults=True)
    u.set_defaults(func=cmd_usage, endpoint=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.func(a))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
