"""Vendor comparison pricing through the web API."""

from __future__ import annotations

import json

import pytest
from app.api import handle

from prompt_cost.pricing import resolve_model
from prompt_cost.tokens import estimate_tokens


def compare(body):
    status, headers, payload = handle("POST", "/api/compare", {}, json.dumps(body))
    assert headers["content-type"].startswith("application/json")
    return status, json.loads(payload)


@pytest.mark.parametrize("tokens", [199_999, 200_000, 200_001])
def test_compare_applies_the_same_context_tier_with_or_without_a_cache_hit(tokens):
    status, data = compare({"prompt": {"tokens": tokens}, "output_tokens": 1_000})
    assert status == 200, data
    assert data["ok"] is True
    assert data["input_is_estimated"] is False
    rows = {(row["platform"], row["model"]): row for row in data["rows"]}
    expected = {
        ("gemini", "gemini-3.1-pro-preview"): (
            tokens > 200_000,
            (4, 0.40, 18) if tokens > 200_000 else (2, 0.20, 12),
        ),
        ("xai", "grok-4.7"): (
            tokens >= 200_000,
            (4, 1, 12) if tokens >= 200_000 else (2, 0.50, 6),
        ),
    }
    for key, (long_context, (input_rate, cache_rate, output_rate)) in expected.items():
        row = rows[key]
        assert row["input_tokens"] == tokens
        assert row["output_tokens"] == 1_000
        assert row["long_context"] is long_context
        assert row["unavailable_reason"] is None
        assert row["cache_unavailable_reason"] is None
        uncached = row["uncached_cost"]
        cached = row["cached_cost"]
        output_cost = output_rate / 1_000
        uncached_input_cost = tokens * input_rate / 1_000_000
        cache_read_cost = tokens * cache_rate / 1_000_000
        assert uncached["input"] == pytest.approx(uncached_input_cost)
        assert uncached["cache_read"] == 0
        assert uncached["output"] == pytest.approx(output_cost)
        assert uncached["total"] == pytest.approx(uncached_input_cost + output_cost)
        assert cached["input"] == 0
        assert cached["cache_read"] == pytest.approx(cache_read_cost)
        assert cached["output"] == pytest.approx(output_cost)
        assert cached["total"] == pytest.approx(cache_read_cost + output_cost)


@pytest.mark.parametrize(("tokens", "cache_available"), [(4_095, False), (4_096, True)])
def test_compare_respects_gemini_minimum_cacheable_prompt(tokens, cache_available):
    status, data = compare({"prompt": {"tokens": tokens}})
    assert status == 200, data
    [gemini] = [row for row in data["rows"] if row["platform"] == "gemini"]
    assert gemini["uncached_cost"] is not None
    assert (gemini["cached_cost"] is not None) is cache_available
    assert (gemini["cache_unavailable_reason"] is None) is cache_available


@pytest.mark.parametrize(("output_tokens", "fits"), [(500, True), (501, False)])
def test_compare_counts_output_budget_against_grok_context_window(output_tokens, fits):
    status, data = compare({"prompt": {"tokens": 499_500}, "output_tokens": output_tokens})
    assert status == 200, data
    [grok] = [row for row in data["rows"] if row["platform"] == "xai"]
    assert (grok["unavailable_reason"] is None) is fits
    assert (grok["uncached_cost"] is not None) is fits
    assert (grok["cached_cost"] is not None) is fits


def test_compare_keeps_feasible_models_and_marks_oversized_rows():
    status, data = compare({"prompt": {"tokens": 3_000_000}, "output_tokens": 1_000})
    assert status == 200, data
    rows = {(row["platform"], row["model"]): row for row in data["rows"]}
    subq = rows["subq", "subq-savant-1.4"]
    assert subq["unavailable_reason"] is None
    assert subq["uncached_cost"]["total"] == pytest.approx(0.3005)
    assert subq["cached_cost"]["total"] == pytest.approx(0.0305)
    assert subq["long_context"] is False
    for key in [("gemini", "gemini-3.1-pro-preview"), ("xai", "grok-4.7")]:
        row = rows[key]
        assert row["unavailable_reason"]
        assert row["uncached_cost"] is None
        assert row["cached_cost"] is None


def test_compare_pasted_text_uses_model_specific_estimates_and_a_default_output_budget():
    prompt = "Use this text as input. " * 1_000
    status, data = compare({"prompt": prompt})
    assert status == 200, data
    assert data["input_is_estimated"] is True
    rows = {row["platform"]: row for row in data["rows"]}
    assert {"anthropic", "openai", "gemini", "xai", "subq"} <= rows.keys()
    assert rows["anthropic"]["input_tokens"] > rows["openai"]["input_tokens"]
    for row in data["rows"]:
        assert row["input_tokens"] == estimate_tokens(prompt, resolve_model(row["model"]))
        assert row["output_tokens"] == 500


def test_compare_character_count_matches_literal_unicode_text():
    prompt = "ASCII, café, and supplementary characters \U00010348." * 250
    text_status, text_data = compare({"prompt": prompt, "output_tokens": 1_000})
    count_status, count_data = compare(
        {"prompt": {"characters": len(prompt)}, "output_tokens": 1_000}
    )
    assert text_status == count_status == 200
    assert count_data["input_is_estimated"] is True
    assert count_data == text_data


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": "   "},
        {"prompt": ["literal text"]},
        {"prompt": {"file": "prompt.txt"}},
        {"prompt": {"tokens": True}},
        {"prompt": {"tokens": -1}},
        {"prompt": {"tokens": 2.5}},
        {"prompt": {"characters": True}},
        {"prompt": {"characters": 0}},
        {"prompt": {"characters": -1}},
        {"prompt": {"characters": 2.5}},
        {"prompt": {"characters": 100, "tokens": 25}},
        {"prompt": "hello", "output_tokens": -1},
        {"prompt": "hello", "output_tokens": True},
    ],
)
def test_compare_rejects_malformed_prompts_and_token_counts(body):
    status, data = compare(body)
    assert status == 400, data
    assert data["ok"] is False
