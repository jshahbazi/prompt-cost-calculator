"""HTTP request handling for llmpromptcost.site.

Pure Python: ``handle`` takes request primitives and returns
``(status, headers, body)`` so the same code runs under Cloudflare Workers
and in ordinary local tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prompt_cost.pricing import (
    PLATFORMS,
    cache_policy,
    long_context_cutoff,
    platform_models,
    pricing_source,
)
from prompt_cost.report import sim_json
from prompt_cost.scenario import load, parse_duration
from prompt_cost.sim import Settings, policy_comparisons, simulate, unit_rates
from prompt_cost.usage import load_usage

from .compare import compare
from .ui import INDEX_HTML, LLMS_TXT

SERVICE = "llmpromptcost"
VERSION = "1.0.0"
MAX_BODY = 2_000_000
BASE_DIR = Path("/")

CORS = {
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-allow-headers": "content-type",
    "access-control-max-age": "86400",
    # Prices change on deploy; never let an intermediary serve a stale table.
    "cache-control": "no-store",
}

OVERRIDE_KEYS = ("model", "ttl", "caching", "tokenizer", "platform", "endpoint", "region")


def handle(
    method: str, path: str, query: dict[str, str], body_text: str
) -> tuple[int, dict[str, str], str]:
    """Route one request to ``(status, headers, body)``."""
    method = method.upper()
    if method == "OPTIONS":
        return 204, dict(CORS), ""
    try:
        if method == "GET" and path in ("/", "/index.html"):
            return _html(INDEX_HTML)
        if method == "GET" and path == "/health":
            return _json(200, {"ok": True, "service": SERVICE, "version": VERSION})
        if method == "GET" and path in ("/api", "/api/"):
            return _json(200, _descriptor())
        if method == "GET" and path == "/api/models":
            return _json(200, _models(query))
        if method == "POST" and path == "/api/estimate":
            return _json(200, _estimate(_body(body_text)))
        if method == "POST" and path == "/api/compare":
            return _json(200, compare(_body(body_text)))
        if method == "POST" and path == "/api/usage":
            return _json(200, _usage(_body(body_text)))
        if method == "POST" and path == "/api/session":
            return _json(200, _session(_body(body_text)))
        if method == "GET" and path == "/llms.txt":
            return _text(LLMS_TXT)
        if method == "GET" and path == "/openapi.json":
            return _json(200, _openapi())
        return _json(404, _error("not_found", f"no route for {method} {path}"))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        message = str(exc) or type(exc).__name__
        return _json(400, _error("invalid_request", message))
    except Exception as exc:  # noqa: BLE001 - report, never crash the worker
        return _json(500, _error("internal_error", f"{type(exc).__name__}: {exc}"))


# --- request helpers -------------------------------------------------------


def _body(body_text: str) -> dict[str, Any]:
    if len(body_text) > MAX_BODY:
        raise ValueError(f"request body is larger than {MAX_BODY} bytes")
    if not body_text.strip():
        raise ValueError("request body must be a JSON object")
    try:
        payload = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON body: {exc.msg} (line {exc.lineno})") from exc
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def _options(body: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key in OVERRIDE_KEYS:
        if body.get(key) is not None:
            options[key] = body[key]
    geo = body.get("geo", body.get("inference_geo"))
    if geo is not None:
        options["inference_geo"] = geo
    if body.get("batch") is not None:
        options["batch"] = body["batch"]
    if body.get("fast"):
        options["speed"] = "fast"
    if options.get("platform") is not None and options["platform"] not in PLATFORMS:
        raise ValueError(
            f"unknown platform {options['platform']!r} (use one of {', '.join(PLATFORMS)})"
        )
    if options.get("tokenizer") not in (None, "auto", "estimate"):
        raise ValueError(
            "the hosted API supports tokenizer 'auto' or 'estimate' only "
            "(no provider credentials are configured)"
        )
    return options


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _text_sources(value: Any) -> list[Any] | None:
    """Bare strings mean literal text here, not a file path."""
    items = _as_list(value)
    if not items:
        return None
    return [{"text": item} if isinstance(item, str) else item for item in items]


# --- endpoints -------------------------------------------------------------


def _sim_payload(loaded: Any, what_if: bool) -> dict[str, Any]:
    result = simulate(loaded.prefix, loaded.requests, loaded.settings)
    details = (
        None
        if not what_if
        else policy_comparisons(loaded.prefix, loaded.requests, loaded.settings)
    )
    alt = None if details is None else {name: value.total for name, value in details.items()}
    payload = sim_json(result, alt, loaded.counter.exact, details, loaded.counter.provenance)
    payload["ok"] = True
    return payload


def _estimate(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("prompt") is None:
        raise ValueError(
            "prompt is required: literal text, {text: ...}, {tokens: N}, "
            "{image: 'WxH'}, or a list of these"
        )
    context: dict[str, Any] = {
        "system": body.get("system"),
        "claude_md": _text_sources(body.get("claude_md")),
        "files": _text_sources(body.get("attach")),
        "builtin_tools": _as_list(body.get("builtin_tools")),
    }
    tools = body.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    if isinstance(tools, dict) and "tools" in tools:
        tools = tools["tools"]
    if tools is not None:
        context["tools"] = tools
    request: dict[str, Any] = {
        "label": body.get("label", "prompt"),
        "user": body["prompt"],
        "duration": body.get("duration", 0),
        "thinking_tokens": body.get("thinking_tokens", 0),
        "web_searches": body.get("web_searches", 0),
    }
    if body.get("output") is not None:
        request["output"] = body["output"]
    request["output_tokens"] = body.get("output_tokens") or 0
    requests = [request]
    if body.get("prior_gap") is not None:
        gap = parse_duration(body["prior_gap"])
        requests = [
            {
                "label": "previous request",
                "at": -gap,
                "user": {"tokens": 1, "id": "prior"},
                "counted": False,
                "new_conversation": True,
            },
            {**request, "at": 0, "new_conversation": True},
        ]
    spec = {
        "context": context,
        "requests": requests,
        "tool_choice": body.get("tool_choice", "auto"),
    }
    loaded = load(spec, BASE_DIR, _options(body))
    return _sim_payload(loaded, what_if=not body.get("no_what_if", False))


def _session(body: dict[str, Any]) -> dict[str, Any]:
    scenario = body.get("scenario")
    if not isinstance(scenario, dict):
        raise ValueError(
            "scenario is required: an object with optional 'context' and a 'requests' list "
            "(JSON form of a prompt-cost scenario file)"
        )
    loaded = load(scenario, BASE_DIR, _options(body))
    return _sim_payload(loaded, what_if=not body.get("no_what_if", False))


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    usage = body.get("usage", body.get("records"))
    if usage is None:
        raise ValueError(
            "usage is required: a response/usage object, an array of them, "
            "or a JSON/JSONL string"
        )
    content = usage if isinstance(usage, str) else json.dumps(usage)
    result = load_usage(
        None,
        model=body.get("model"),
        platform=body.get("platform") or "anthropic",
        endpoint=body.get("endpoint"),
        region=body.get("region") or "us-east-1",
        batch=bool(body.get("batch", False)),
        fast=bool(body.get("fast", False)),
        ttl=body.get("ttl"),
        content=content,
    )
    result["ok"] = True
    return result


def _models(query: dict[str, str]) -> dict[str, Any]:
    platform = query.get("platform", "anthropic")
    if platform not in PLATFORMS:
        raise ValueError(f"unknown platform {platform!r} (use one of {', '.join(PLATFORMS)})")
    endpoint = query.get("endpoint", "global")
    region = query.get("region", "us-east-1")
    rows = []
    for model in platform_models(platform, endpoint, region):
        policy = cache_policy(model, platform)
        settings = Settings(model, platform=platform, endpoint=endpoint, region=region)
        row = {
            "model": model.model_id,
            "name": model.name,
            "provider": model.provider,
            **_model_rates(unit_rates(model, settings)),
            "min_cacheable": policy.min_cacheable,
            "cache_ttls": list(policy.ttls) if policy.simulated else [],
            "cache_simulated": policy.simulated,
        }
        cutoff = long_context_cutoff(model, platform)
        if cutoff is not None:
            threshold_tokens, inclusive = cutoff
            long_input = threshold_tokens if inclusive else threshold_tokens + 1
            row["long_context"] = {
                "threshold_tokens": threshold_tokens,
                "inclusive": inclusive,
                **_model_rates(unit_rates(model, settings, total_input=long_input)),
            }
        rows.append(row)
    return {
        "ok": True,
        "platform": platform,
        "endpoint": endpoint,
        "region": region,
        "pricing_source": pricing_source(platform),
        "unit": "USD per million tokens",
        "models": rows,
    }


def _model_rates(rates: dict[str, float | None]) -> dict[str, float | None]:
    return {
        "input": rates["input"],
        "cache_write_5m": rates.get("cache-write", rates.get("5m-write")),
        "cache_write_1h": rates.get("1h-write"),
        "cache_read": rates["cache-read"],
        "output": rates["output"],
    }


def _descriptor() -> dict[str, Any]:
    return {
        "ok": True,
        "service": SERVICE,
        "version": VERSION,
        "docs": "/llms.txt",
        "pricing_sources": {platform: pricing_source(platform) for platform in PLATFORMS},
        "endpoints": [
            {
                "method": "GET",
                "path": "/api/models",
                "description": (
                    "Standard and applicable long-context rates. Query: platform, endpoint, region."
                ),
            },
            {
                "method": "POST",
                "path": "/api/estimate",
                "description": "Cost one request from its parts (prompt, tools, output, timing).",
            },
            {
                "method": "POST",
                "path": "/api/compare",
                "description": "Compare one prompt at standard rates with and without a cache hit.",
            },
            {
                "method": "POST",
                "path": "/api/session",
                "description": "Simulate a timed multi-request scenario, including cache expiry.",
            },
            {
                "method": "POST",
                "path": "/api/usage",
                "description": "Price recorded API usage, including cache and reasoning tokens.",
            },
        ],
    }


def _openapi() -> dict[str, Any]:
    model_option = {"type": "string", "description": "Model ID, e.g. claude-sonnet-4-6."}
    platform_option = {
        "type": "string",
        "enum": list(PLATFORMS),
        "default": "anthropic",
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "LLM Prompt Cost API",
            "version": VERSION,
            "description": (
                "Prompt, cache and output token pricing for Anthropic, OpenAI, "
                "Google Vertex AI, Amazon Bedrock, Gemini, xAI and SubQ. All amounts in USD."
            ),
            "license": {"name": "MIT"},
        },
        "servers": [{"url": "https://llmpromptcost.site"}],
        "paths": {
            "/api/models": {
                "get": {
                    "summary": "Price table",
                    "parameters": [
                        {"name": "platform", "in": "query", "schema": platform_option},
                        {"name": "endpoint", "in": "query", "schema": {"type": "string"}},
                        {"name": "region", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {
                        "200": {
                            "description": (
                                "Model rates per million tokens with any long-context tiers"
                            )
                        }
                    },
                }
            },
            "/api/estimate": {
                "post": {
                    "summary": "Cost one request",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["prompt"],
                                    "properties": {
                                        "prompt": {
                                            "description": (
                                                "Content source: text, {text}, {tokens}, "
                                                "{image}, or a list of these."
                                            )
                                        },
                                        "model": model_option,
                                        "platform": platform_option,
                                        "system": {"type": "string"},
                                        "claude_md": {},
                                        "attach": {},
                                        "tools": {"type": "array"},
                                        "builtin_tools": {
                                            "type": "array",
                                            "items": {"enum": ["bash", "text_editor"]},
                                        },
                                        "output": {"type": "string"},
                                        "output_tokens": {"type": "integer"},
                                        "thinking_tokens": {"type": "integer"},
                                        "duration": {"type": "string"},
                                        "prior_gap": {"type": "string"},
                                        "web_searches": {"type": "integer"},
                                        "ttl": {"enum": ["5m", "30m", "1h"]},
                                        "caching": {"enum": ["auto", "system", "tail", "none"]},
                                        "batch": {"type": "boolean"},
                                        "fast": {"type": "boolean"},
                                        "geo": {"enum": ["global", "us"]},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Cost breakdown"}},
                }
            },
            "/api/session": {
                "post": {
                    "summary": "Simulate a timed scenario",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["scenario"],
                                    "properties": {
                                        "scenario": {"type": "object"},
                                        "model": model_option,
                                        "platform": platform_option,
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Cost breakdown"}},
                }
            },
            "/api/compare": {
                "post": {
                    "summary": "Compare standard prompt costs across providers",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["prompt"],
                                    "properties": {
                                        "prompt": {
                                            "description": (
                                                "Text, {characters: N}, or {tokens: N}."
                                            )
                                        },
                                        "output_tokens": {
                                            "type": "integer", "minimum": 0, "default": 500
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {"description": "Uncached and hypothetical full cache-hit costs"}
                    },
                }
            },
            "/api/usage": {
                "post": {
                    "summary": "Price recorded usage",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["usage"],
                                    "properties": {
                                        "usage": {},
                                        "model": model_option,
                                        "platform": platform_option,
                                        "ttl": {"enum": ["5m", "30m", "1h"]},
                                        "batch": {"type": "boolean"},
                                        "fast": {"type": "boolean"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Cost breakdown"}},
                }
            },
        },
    }


# --- response helpers ------------------------------------------------------


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"type": kind, "message": message}}


def _json(status: int, payload: dict[str, Any]) -> tuple[int, dict[str, str], str]:
    headers = {"content-type": "application/json; charset=utf-8", **CORS}
    return status, headers, json.dumps(payload, default=str)


def _html(page: str) -> tuple[int, dict[str, str], str]:
    headers = {"content-type": "text/html; charset=utf-8", **CORS}
    return 200, headers, page


def _text(text: str) -> tuple[int, dict[str, str], str]:
    headers = {"content-type": "text/plain; charset=utf-8", **CORS}
    return 200, headers, text
