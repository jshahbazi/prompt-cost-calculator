"""End-to-end tests for the web API handlers (no Workers runtime needed)."""

from __future__ import annotations

import json

import pytest
from app.api import handle


def call(method: str, path: str, body: object | None = None, query: str = ""):
    text = "" if body is None else json.dumps(body)
    status, headers, payload = handle(method, path, _query(query), text)
    assert headers["content-type"].startswith(("application/json", "text/", "text/html"))
    return status, (json.loads(payload) if payload else None)


def _query(raw: str) -> dict[str, str]:
    from urllib.parse import parse_qs

    return {key: values[-1] for key, values in parse_qs(raw).items()}


def test_health():
    status, data = call("GET", "/health")
    assert status == 200
    assert data["ok"] is True


def test_index_is_html():
    status, _, page = handle("GET", "/", {}, "")
    assert status == 200
    assert "<title>LLM Prompt Cost</title>" in page


def test_models_anthropic():
    status, data = call("GET", "/api/models", query="platform=anthropic")
    assert status == 200
    assert data["models"]
    row = data["models"][0]
    assert {"model", "input", "output", "cache_read", "min_cacheable"} <= row.keys()


@pytest.mark.parametrize(
    ("platform", "model", "standard", "cutoff", "inclusive", "long"),
    [
        ("gemini", "gemini-3.1-pro-preview", (2, 0.20, 12), 200_000, False, (4, 0.40, 18)),
        ("xai", "grok-4.7", (2, 0.50, 6), 200_000, True, (4, 1, 12)),
        ("subq", "subq-savant-1.4", (0.10, 0.01, 0.50), None, None, None),
        ("anthropic", "claude-haiku-5-5", (0.10, 0.01, 0.50), 100_000, False, (0.50, 0.05, 2.50)),
        ("openai", "gpt-6-luna", (0.10, 0.01, 0.50), 272_000, False, (0.20, 0.02, 0.75)),
    ],
)
def test_models_price_tiers(platform, model, standard, cutoff, inclusive, long):
    status, data = call("GET", "/api/models", query=f"platform={platform}")
    assert status == 200, data
    assert data["unit"] == "USD per million tokens"
    row = next(row for row in data["models"] if row["model"] == model)
    assert (row["input"], row["cache_read"], row["output"]) == pytest.approx(standard)
    if cutoff is None:
        assert "long_context" not in row
        return
    tier = row["long_context"]
    assert tier["threshold_tokens"] == cutoff
    assert tier["inclusive"] is inclusive
    assert (tier["input"], tier["cache_read"], tier["output"]) == pytest.approx(long)


@pytest.mark.parametrize(
    ("platform", "model", "rates"),
    [
        ("gemini", "gemini-3.1-pro-preview", [(2, 12), (2, 12), (4, 18)]),
        ("xai", "grok-4.7", [(2, 6), (4, 12), (4, 12)]),
        ("subq", "subq-savant-1.4", [(0.10, 0.50)] * 3),
    ],
)
def test_estimate_around_200k_boundary(platform, model, rates):
    output, input_counts = 1_000, (199_999, 200_000, 200_001)
    for tokens, (input_rate, output_rate) in zip(input_counts, rates, strict=True):
        status, data = call(
            "POST",
            "/api/estimate",
            {
                "platform": platform,
                "model": model,
                "prompt": {"tokens": tokens},
                "output_tokens": output,
            },
        )
        assert status == 200, data
        priced = data["requests"][0]
        assert priced["total_input"] == tokens
        assert priced["cost"]["input"] == pytest.approx(tokens * input_rate / 1_000_000)
        assert priced["cost"]["output"] == pytest.approx(output * output_rate / 1_000_000)


def test_models_unknown_platform():
    status, data = call("GET", "/api/models", query="platform=nope")
    assert status == 400
    assert data["ok"] is False


def test_estimate_basic():
    status, data = call(
        "POST",
        "/api/estimate",
        {
            "model": "claude-sonnet-4-6",
            "prompt": "Hello world, this is a test prompt for costing.",
            "output_tokens": 500,
        },
    )
    assert status == 200, data
    assert data["ok"] is True
    assert data["requests"][0]["cost"]["total"] > 0
    assert data["what_if"] is not None


def test_estimate_no_what_if():
    status, data = call(
        "POST",
        "/api/estimate",
        {"model": "claude-sonnet-4-6", "prompt": "hi", "no_what_if": True},
    )
    assert status == 200
    assert data["what_if"] is None


def test_estimate_rejects_api_tokenizer():
    status, data = call(
        "POST", "/api/estimate", {"prompt": "hi", "tokenizer": "api"}
    )
    assert status == 400
    assert "tokenizer" in data["error"]["message"]


def test_estimate_requires_prompt():
    status, data = call("POST", "/api/estimate", {"output_tokens": 10})
    assert status == 400
    assert "prompt" in data["error"]["message"]


def test_estimate_unknown_model():
    status, data = call("POST", "/api/estimate", {"model": "nope", "prompt": "hi"})
    assert status == 400
    assert data["ok"] is False


def test_estimate_with_system_and_tools():
    status, data = call(
        "POST",
        "/api/estimate",
        {
            "model": "claude-sonnet-4-6",
            "system": "You are a careful assistant.",
            "claude_md": "Project rules go here.",
            "tools": [{"name": "lookup", "description": "Look something up", "input_schema": {}}],
            "prompt": "Use the tool.",
            "output_tokens": 100,
        },
    )
    assert status == 200, data
    assert data["requests"][0]["total_input"] > 0


def test_usage_anthropic():
    status, data = call(
        "POST",
        "/api/usage",
        {
            "platform": "anthropic",
            "usage": {
                "model": "claude-sonnet-4-6",
                "usage": {"input_tokens": 1200, "output_tokens": 350},
            },
        },
    )
    assert status == 200, data
    assert data["ok"] is True
    assert data["total"] > 0


def test_usage_jsonl_string():
    line = json.dumps(
        {"model": "claude-sonnet-4-6", "usage": {"input_tokens": 10, "output_tokens": 5}}
    )
    status, data = call("POST", "/api/usage", {"usage": line + "\n" + line})
    assert status == 200, data
    assert len(data["requests"]) == 2


def test_session():
    status, data = call(
        "POST",
        "/api/session",
        {
            "model": "claude-sonnet-4-6",
            "scenario": {
                "context": {"system": "You are helpful."},
                "requests": [
                    {"user": "first question", "output_tokens": 200},
                    {"user": "second question", "output_tokens": 200, "gap": "2m"},
                ],
            },
        },
    )
    assert status == 200, data
    assert data["ok"] is True
    assert len(data["requests"]) == 2


def test_options_preflight():
    status, headers, body = handle("OPTIONS", "/api/estimate", {}, "")
    assert status == 204
    assert headers["access-control-allow-origin"] == "*"
    assert body == ""


def test_unknown_route():
    status, data = call("GET", "/nope")
    assert status == 404


def test_bad_json_body():
    status, headers, payload = handle("POST", "/api/estimate", {}, "{not json")
    assert status == 400
    assert json.loads(payload)["ok"] is False
