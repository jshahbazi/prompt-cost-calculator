"""prompt-cost: recorded Claude usage and request cost estimates, caching included.

estimate    one request built from files/flags (prompt, CLAUDE.md, tools, output, timing)
session     a timed multi-request scenario file (YAML/JSON) with cache expiry
transcript  price a real Claude Code session's recorded billing attempts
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
    MODELS,
    PLATFORMS,
    PRICING_AS_OF,
    PRICING_SOURCE,
    VERTEX_AVAILABILITY,
    VERTEX_ENDPOINT_MULT,
    VERTEX_PRICING_AS_OF,
    VERTEX_PRICING_SOURCE,
)
from .scenario import Loaded, load, load_file, parse_duration
from .sim import Settings, policy_comparisons, simulate, unit_rates
from .transcript import find_transcript, load_transcript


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
    p.add_argument("--model", help="model id (default claude-opus-5)")
    p.add_argument("--ttl", choices=["5m", "1h"], help="cache TTL for writes (default 5m)")
    p.add_argument(
        "--caching",
        choices=["auto", "system", "tail", "none"],
        help="auto = breakpoint after stable context + last block (default)",
    )
    p.add_argument("--batch", action="store_true", default=None, help="Batch API (50%% off)")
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
        help="fast mode (Opus 5.5 / 5 / 4.8)",
    )
    p.add_argument(
        "--tokenizer",
        choices=["auto", "api", "vertex", "estimate"],
        help="auto = Claude API if ANTHROPIC_API_KEY, else Vertex if a project is set, "
        "else a character estimate",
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
        help="whose price list: anthropic (Claude API, default) or vertex (Google Cloud)",
    )
    p.add_argument(
        "--endpoint",
        choices=list(VERTEX_ENDPOINT_MULT),
        default="global" if defaults else None,
        help="Vertex endpoint: global (list price) or a regional/multi-region one (+10%%)",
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
    path = find_transcript(a.ref)
    result = load_transcript(
        path, include_subagents=not a.no_subagents, platform=a.platform, endpoint=a.endpoint
    )
    if a.json:
        print(json.dumps(report.transcript_json(result), indent=2, default=str))
    else:
        print(report.render_transcript(result, per_request=a.per_request, top=a.top))
    return 0 if result.complete else 2


def cmd_models(a: argparse.Namespace) -> int:
    if a.platform == "vertex":
        print(
            f"{VERTEX_PRICING_SOURCE} (as of {VERTEX_PRICING_AS_OF}); endpoint {a.endpoint}; "
            "USD per million tokens\n"
        )
        models = [m for m in MODELS.values() if m.model_id in VERTEX_AVAILABILITY]
    else:
        print(f"{PRICING_SOURCE} (as of {PRICING_AS_OF}); USD per million tokens\n")
        models = list(MODELS.values())
    rows = []
    for m in models:
        r = unit_rates(m, Settings(m, platform=a.platform, endpoint=a.endpoint))
        fast = "-"
        if m.fast_input and a.platform == "anthropic":
            fast = f"{m.fast_input:g}/{m.fast_output:g}"
        listed = ""
        if a.platform == "vertex" and a.endpoint not in VERTEX_AVAILABILITY[m.model_id]:
            listed = "not offered here"
        rows.append(
            [m.model_id, *(f"{v:.4g}" for v in r.values()), fast, f"{m.min_cacheable:,}", listed]
        )
    headers = ["model", "input", "5m-write", "1h-write", "cache-read", "output", "fast in/out"]
    print(report._table([*headers, "min-cache", ""], rows, right={1, 2, 3, 4, 5, 7}))
    if a.platform == "vertex":
        print(
            "\nModifiers: batch 0.5x | regional/multi-region endpoints 1.1x | Sonnet 4.5 >=200K "
            "input: all tokens at $6/$22.50 | web search $10/1k | no fast mode"
        )
    else:
        print(
            "\nModifiers: batch 0.5x | inference_geo=us 1.1x (4.6+) | web search $10/1k | "
            "cache multipliers stack on fast-mode rates"
        )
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
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.func(a))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
