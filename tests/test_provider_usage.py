from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from prompt_cost.usage import load_usage, price_recorded_usage


def _responses(*, model: str = "gpt-5.6-sol", write: int | None = 500) -> dict[str, Any]:
    details = {"cached_tokens": 1000}
    if write is not None:
        details["cache_write_tokens"] = write
    return {
        "model": model,
        "usage": {
            "input_tokens": 2000,
            "input_tokens_details": details,
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 150},
            "total_tokens": 2200,
        },
    }


def test_responses_cache_categories_are_disjoint_and_reasoning_is_a_subset() -> None:
    result = price_recorded_usage(_responses(), platform="openai")
    assert result["tokens"] == {
        "input": 2000,
        "uncached": 500,
        "cache_read": 1000,
        "cache_write": 500,
        "cache_write_5m": 0,
        "cache_write_1h": 0,
        "output": 200,
        "reasoning": 150,
    }
    assert result["complete"] and not result["estimated"]
    assert result["requests"][0]["schema"] == "openai_responses"
    assert result["cost"]["cache_write"] > result["cost"]["input"]


def test_chat_completions_and_legacy_cache_rates() -> None:
    result = price_recorded_usage(
        {
            "model": "gpt-4.1",
            "usage": {
                "prompt_tokens": 2000,
                "prompt_tokens_details": {"cached_tokens": 1000},
                "completion_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 150},
                "total_tokens": 2200,
            },
        },
        platform="openai",
    )
    assert result["tokens"]["uncached"] == 1000
    assert result["tokens"]["output"] == 200
    assert result["requests"][0]["schema"] == "openai_chat_completions"
    assert result["complete"]
    assert result["total"] == pytest.approx(0.0041)


def test_modern_missing_cache_write_counter_is_an_explicit_estimate() -> None:
    result = price_recorded_usage(_responses(write=None), platform="openai")
    assert result["status"] == "estimated"
    assert result["estimated"] and not result["complete"]
    assert result["tokens"]["uncached"] == 1000
    assert result["tokens"]["cache_write"] == 0
    assert any("cache-write counter missing" in warning for warning in result["warnings"])
    assert result["requests"][0]["estimated"]


def test_all_input_cached_needs_no_unobserved_write_assumption() -> None:
    record = _responses(write=None)
    record["usage"]["input_tokens_details"]["cached_tokens"] = 2000
    assert price_recorded_usage(record, platform="openai")["complete"]


def test_missing_cached_counter_is_not_presented_as_measured_zero() -> None:
    result = price_recorded_usage(
        {
            "input_tokens": 100,
            "output_tokens": 10,
            "input_tokens_details": {"cache_write_tokens": 0},
        },
        model="gpt-5.6-sol",
        platform="openai",
    )
    assert result["estimated"]
    assert any("cache-read counter missing" in warning for warning in result["warnings"])


def test_explicit_write_alias_is_not_counted_twice() -> None:
    record = _responses()
    record["usage"]["cache_write_tokens"] = 500
    result = price_recorded_usage(record, platform="openai")
    assert result["tokens"]["cache_write"] == 500
    record["usage"]["cache_write_tokens"] = 499
    with pytest.raises(ValueError, match="conflicting usage counters"):
        price_recorded_usage(record, platform="openai")


def test_anthropic_input_excludes_cache_and_ttl_breakdown_is_authoritative() -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 200,
                "cache_read_input_tokens": 1000,
                "cache_creation_input_tokens": 500,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 200,
                    "ephemeral_1h_input_tokens": 300,
                },
            },
        }
    )
    assert result["tokens"]["input"] == 1600
    assert result["tokens"]["uncached"] == 100
    assert result["tokens"]["cache_write_5m"] == 200
    assert result["tokens"]["cache_write_1h"] == 300
    assert result["total"] == pytest.approx(0.0041)
    assert result["complete"]


def test_bedrock_converse_input_excludes_both_cache_categories() -> None:
    result = price_recorded_usage(
        {
            "modelId": "global.anthropic.claude-sonnet-5-5",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "cacheReadInputTokens": 1000,
                "cacheWriteInputTokens": 500,
                "cacheDetails": [
                    {"ttl": "1h", "inputTokens": 300},
                    {"ttl": "5m", "inputTokens": 200},
                ],
            },
        },
        platform="bedrock",
    )
    assert result["tokens"]["input"] == 1600
    assert result["tokens"]["uncached"] == 100
    assert result["tokens"]["cache_write"] == 500
    assert result["total"] == pytest.approx(0.0041)
    assert result["requests"][0]["schema"] == "bedrock_converse"
    assert result["complete"]


def test_openai_responses_on_bedrock_have_inclusive_input() -> None:
    result = price_recorded_usage(_responses(model="global.openai.gpt-5.6-sol"), platform="bedrock")
    assert result["tokens"]["input"] == 2000
    assert result["tokens"]["uncached"] == 500
    assert result["tokens"]["cache_write"] == 500
    assert result["complete"]


def test_bedrock_gpt_oss_converse_supports_output_reasoning_subset() -> None:
    result = price_recorded_usage(
        {
            "inputTokens": 1000,
            "outputTokens": 200,
            "reasoningTokens": 150,
        },
        model="openai.gpt-oss-120b-1:0",
        platform="bedrock",
        endpoint="regional",
    )
    assert result["tokens"]["input"] == 1000
    assert result["tokens"]["output"] == 200
    assert result["tokens"]["reasoning"] == 150
    assert result["requests"][0]["provider"] == "openai"


def test_bedrock_gpt_oss_chat_without_cache_details_has_no_billing_assumption() -> None:
    result = price_recorded_usage(
        {
            "model": "openai.gpt-oss-120b-1:0",
            "usage": {"prompt_tokens": 2000, "completion_tokens": 200, "total_tokens": 2200},
        },
        platform="bedrock",
    )
    assert result["endpoint"] == "regional"
    assert result["complete"]
    assert result["warnings"] == []
    assert result["total"] == pytest.approx(0.00042)


def test_converse_bare_usage_requires_bedrock_and_model_identity() -> None:
    usage = {"inputTokens": 100, "outputTokens": 10}
    with pytest.raises(ValueError, match="model missing"):
        price_recorded_usage(usage, platform="bedrock")
    with pytest.raises(ValueError, match="requires --platform bedrock"):
        price_recorded_usage(usage, model="claude-sonnet-5-5")


def test_ttl_missing_warns_and_explicit_ttl_removes_the_assumption() -> None:
    usage = {"input_tokens": 100, "output_tokens": 10, "cache_creation_input_tokens": 1000}
    estimated = price_recorded_usage(usage, model="claude-sonnet-5-5")
    measured = price_recorded_usage(usage, model="claude-sonnet-5-5", ttl="1h")
    assert estimated["estimated"]
    assert estimated["tokens"]["cache_write_5m"] == 1000
    assert any("TTL missing" in warning for warning in estimated["warnings"])
    assert measured["complete"]
    assert measured["tokens"]["cache_write_1h"] == 1000
    assert measured["cost"]["cache_write"] > estimated["cost"]["cache_write"]


def test_response_identity_takes_precedence_over_fallback_model() -> None:
    result = price_recorded_usage(
        _responses(model="gpt-4.1", write=0), model="gpt-5.6-sol", platform="openai"
    )
    assert result["requests"][0]["model"] == "gpt-4.1"


def test_array_and_jsonl_preserve_each_models_usage(tmp_path: Path) -> None:
    records = [_responses(), _responses(model="gpt-4.1", write=0)]
    expected = price_recorded_usage(records, platform="openai")
    path = tmp_path / "responses.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    result = load_usage(path, platform="openai")
    assert result["tokens"]["input"] == 4000
    assert result["total"] == expected["total"]
    assert [row["model"] for row in result["requests"]] == ["gpt-5.6-sol", "gpt-4.1"]
    assert result["path"] == str(path)


def test_stdin_and_json_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    record = _responses()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(record)))
    stdin = load_usage(None, platform="openai")
    path = tmp_path / "response.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    saved = load_usage(path, platform="openai")
    assert saved["tokens"] == stdin["tokens"]
    assert stdin["path"] == "stdin"


@pytest.mark.parametrize("counter", [-1, 1.5, 1.0, True, "100", None])
def test_non_integer_or_negative_counters_fail(counter: Any) -> None:
    record = _responses()
    record["usage"]["input_tokens"] = counter
    with pytest.raises(ValueError, match="non-negative integer"):
        price_recorded_usage(record, platform="openai")


@pytest.mark.parametrize("change", ["read", "reasoning", "total"])
def test_inconsistent_openai_subsets_fail(change: str) -> None:
    record = _responses()
    if change == "read":
        record["usage"]["input_tokens_details"]["cached_tokens"] = 1900
    elif change == "reasoning":
        record["usage"]["output_tokens_details"]["reasoning_tokens"] = 201
    else:
        record["usage"]["total_tokens"] = 1
    with pytest.raises(ValueError, match="exceeds|does not equal"):
        price_recorded_usage(record, platform="openai")


@pytest.mark.parametrize(
    "usage",
    [
        {
            "input_tokens": 1,
            "output_tokens": 1,
            "cache_creation_input_tokens": 10,
            "cache_creation": {"ephemeral_5m_input_tokens": 11},
        },
        {
            "inputTokens": 1,
            "outputTokens": 1,
            "cacheWriteInputTokens": 10,
            "cacheDetails": [{"ttl": "5m", "inputTokens": 11}],
        },
    ],
)
def test_inconsistent_cache_write_ttl_totals_fail(usage: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="TTL breakdown does not equal"):
        price_recorded_usage(
            usage,
            model="claude-sonnet-5-5",
            platform="bedrock" if "inputTokens" in usage else "anthropic",
        )


def test_unknown_or_invalid_records_never_disappear() -> None:
    with pytest.raises(ValueError, match="record 2:.*unknown model"):
        price_recorded_usage([_responses(), _responses(model="future-unknown")], platform="openai")
    with pytest.raises(ValueError, match="must be a JSON object"):
        price_recorded_usage([_responses(), None], platform="openai")
    with pytest.raises(ValueError, match="missing output_tokens"):
        price_recorded_usage({"input_tokens": 1}, model="gpt-4.1", platform="openai")


@pytest.mark.parametrize(
    "identifier",
    [
        "global.openai.gpt-5.6-sol",
        "us.anthropic.claude-sonnet-5-5",
        "openai.gpt-5.6-sol",
    ],
)
def test_bedrock_ids_require_bedrock_platform(identifier: str) -> None:
    with pytest.raises(ValueError, match="require --platform bedrock"):
        price_recorded_usage(_responses(model=identifier), platform="openai")


def test_inference_profile_route_is_retained_and_conflicts_fail() -> None:
    record = _responses(model="us.openai.gpt-5.6-sol")
    result = price_recorded_usage(record, platform="bedrock")
    assert result["endpoint"] == "us"
    with pytest.raises(ValueError, match="conflicting with"):
        price_recorded_usage(record, platform="bedrock", endpoint="global")


def test_bedrock_batch_cache_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="does not support prompt caching"):
        price_recorded_usage(
            {
                "modelId": "global.anthropic.claude-sonnet-4-5",
                "usage": {"inputTokens": 100, "outputTokens": 10, "cacheReadInputTokens": 1000},
            },
            platform="bedrock",
            batch=True,
        )


@pytest.mark.parametrize("platform,batch", [("vertex", False), ("anthropic", True)])
def test_invalid_fast_modifiers_fail(platform: str, batch: bool) -> None:
    with pytest.raises(ValueError, match="fast mode"):
        price_recorded_usage(
            {"input_tokens": 100, "output_tokens": 10},
            model="claude-opus-5",
            platform=platform,
            batch=batch,
            fast=True,
        )


def test_recorded_anthropic_geography_is_priced_and_preserved() -> None:
    record = {"model": "claude-opus-5", "usage": {"input_tokens": 100, "output_tokens": 10}}
    global_cost = price_recorded_usage(record)
    record["inference_geo"] = "us"
    regional_cost = price_recorded_usage(record)
    assert regional_cost["total"] == pytest.approx(global_cost["total"] * 1.1)
    assert regional_cost["requests"][0]["geo_us"] is True
    with pytest.raises(ValueError, match="--geo applies"):
        price_recorded_usage(record, platform="bedrock", endpoint="us")


@pytest.mark.parametrize("tier", ["priority", "flex", "reserved"])
def test_unselected_or_unsupported_service_tiers_fail(tier: str) -> None:
    record = _responses()
    record["service_tier"] = tier
    with pytest.raises(ValueError, match="service tier"):
        price_recorded_usage(record, platform="openai")


def test_audio_usage_is_not_priced_at_text_rates() -> None:
    record = _responses()
    record["usage"]["output_tokens_details"]["audio_tokens"] = 20
    with pytest.raises(ValueError, match="audio token pricing is not supported"):
        price_recorded_usage(record, platform="openai")


@pytest.mark.parametrize("payload", [[], {}, None])
def test_empty_or_unstructured_payload_fails(payload: Any) -> None:
    with pytest.raises(ValueError):
        price_recorded_usage(payload, platform="openai")


def test_malformed_jsonl_identifies_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(_responses()) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_usage(path, platform="openai")


def test_reports_include_usage_and_price_provenance() -> None:
    result = price_recorded_usage(_responses(), platform="openai")
    assert result["scope"] == "token_usage_only"
    row = result["requests"][0]
    assert row["pricing_source"].startswith("https://")
    assert row["source"].startswith("https://")
    assert row["pricing_as_of"] == "2026-09-30"
    assert row["region"] == "us-east-1"


def test_native_anthropic_nested_geography_uses_the_recorded_rate() -> None:
    record = {
        "model": "claude-opus-5",
        "usage": {"input_tokens": 1000, "output_tokens": 100, "inference_geo": "us"},
    }
    result = price_recorded_usage(record)
    assert result["total"] == pytest.approx(0.00825)
    assert result["requests"][0]["geo_us"] is True
    assert result["complete"]


def test_native_fast_speed_and_batch_tier_require_matching_selected_rates() -> None:
    record = {
        "model": "claude-opus-5",
        "usage": {"input_tokens": 1000, "output_tokens": 100, "speed": "fast"},
    }
    with pytest.raises(ValueError, match="speed 'fast' requires --fast"):
        price_recorded_usage(record)
    record["usage"]["service_tier"] = "standard"
    assert price_recorded_usage(record, fast=True)["total"] == pytest.approx(0.015)
    record["usage"] = {"input_tokens": 1000, "output_tokens": 100, "service_tier": "batch"}
    with pytest.raises(ValueError, match="requires --batch"):
        price_recorded_usage(record)
    assert price_recorded_usage(record, batch=True)["total"] == pytest.approx(0.00375)


def test_anthropic_priority_capacity_is_separate_from_fast_speed() -> None:
    record = {
        "model": "claude-opus-5",
        "usage": {"input_tokens": 1000, "output_tokens": 100, "service_tier": "priority"},
    }
    assert price_recorded_usage(record)["total"] == pytest.approx(0.0075)
    with pytest.raises(ValueError, match="conflicts with --fast"):
        price_recorded_usage(record, fast=True)


@pytest.mark.parametrize(
    "key,outer,nested",
    [
        ("inference_geo", "global", "us"),
        ("service_tier", "standard", "batch"),
        ("speed", "standard", "fast"),
    ],
)
def test_conflicting_outer_and_nested_native_metadata_is_rejected(
    key: str, outer: str, nested: str
) -> None:
    record = {
        "model": "claude-opus-5",
        key: outer,
        "usage": {"input_tokens": 1000, "output_tokens": 100, key: nested},
    }
    with pytest.raises(ValueError, match=f"conflicting recorded {key}"):
        price_recorded_usage(record)


def test_fast_rate_flag_cannot_override_recorded_openai_standard_tier() -> None:
    record = _responses()
    record["service_tier"] = "default"
    with pytest.raises(ValueError, match="conflicts with --fast"):
        price_recorded_usage(record, platform="openai", fast=True)


def test_openai_batch_transport_can_return_a_default_service_tier_body() -> None:
    record = _responses()
    record["service_tier"] = "default"
    assert price_recorded_usage(record, platform="openai", batch=True)["total"] == pytest.approx(
        price_recorded_usage(record, platform="openai")["total"] * 0.5
    )


def test_anthropic_standard_tier_cannot_be_overridden_to_batch() -> None:
    record = {
        "model": "claude-opus-5",
        "usage": {"input_tokens": 100, "output_tokens": 10, "service_tier": "standard"},
    }
    with pytest.raises(ValueError, match="conflicts with --batch"):
        price_recorded_usage(record, batch=True)


def _claude_iterations(entries: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    final = entries[-1]
    return {
        "model": final.get("model", "claude-sonnet-5-5"),
        "usage": {
            "input_tokens": final["input_tokens"],
            "output_tokens": final["output_tokens"],
            "iterations": entries,
        },
        **extra,
    }


def test_native_fallback_prices_each_model_and_never_adds_top_level_duplicates() -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-haiku-4-5",
                    "input_tokens": 200,
                    "output_tokens": 20,
                },
            ]
        )
    )
    assert result["tokens"]["input"] == 1200
    assert result["tokens"]["output"] == 120
    assert result["total"] == pytest.approx(0.0033)
    assert [row["model"] for row in result["requests"]] == ["claude-sonnet-5-5", "claude-haiku-4-5"]
    assert [(row["record_index"], row["iteration_index"]) for row in result["requests"]] == [
        (1, 1),
        (1, 2),
    ]
    assert result["complete"]


def test_compaction_and_tool_loops_price_authoritative_iteration_counts() -> None:
    record = _claude_iterations(
        [
            {"type": "compaction", "input_tokens": 1000, "output_tokens": 100},
            {"type": "message", "input_tokens": 100, "output_tokens": 10},
            {"type": "message", "input_tokens": 200, "output_tokens": 20},
        ]
    )
    record["usage"].update(input_tokens=300, output_tokens=30)
    result = price_recorded_usage(record)
    assert result["tokens"]["input"] == 1300
    assert result["tokens"]["output"] == 130
    assert result["total"] == pytest.approx(0.0039)
    assert result["complete"]


def test_on_demand_compaction_is_billed_despite_zero_top_level_usage() -> None:
    record = _claude_iterations(
        [
            {"type": "compaction", "input_tokens": 1000, "output_tokens": 100},
        ],
        stop_reason="compaction",
    )
    record["usage"].update(input_tokens=0, output_tokens=0)
    result = price_recorded_usage(record)
    assert result["tokens"]["input"] == 1000
    assert result["total"] == pytest.approx(0.003)


def test_advisor_sub_inference_uses_its_own_model_rate() -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {
                    "type": "advisor_message",
                    "model": "claude-haiku-4-5",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                },
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 200,
                    "output_tokens": 20,
                },
            ]
        )
    )
    assert result["total"] == pytest.approx(0.0021)
    assert result["tokens"]["input"] == 1200


def test_zero_output_same_model_iterations_remain_billed() -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {"type": "message", "input_tokens": 1000, "output_tokens": 0},
                {"type": "message", "input_tokens": 200, "output_tokens": 20},
            ]
        )
    )
    assert result["total"] == pytest.approx(0.0026)
    assert result["complete"]


@pytest.mark.parametrize("category,billed", [("bio", True), ("cyber", False), (None, False)])
def test_zero_output_declined_fallback_attempt_uses_the_refusal_category(
    category: str | None, billed: bool
) -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 1000,
                    "output_tokens": 0,
                    "stop_details": {"category": category},
                },
                {
                    "type": "fallback_message",
                    "model": "claude-haiku-4-5",
                    "input_tokens": 200,
                    "output_tokens": 20,
                },
            ]
        )
    )
    assert result["requests"][0]["billed"] is billed
    assert result["total"] == pytest.approx(0.0023 if billed else 0.0003)
    assert result["complete"]


def test_missing_zero_output_refusal_category_cannot_be_reported_complete() -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 1000,
                    "output_tokens": 0,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-haiku-4-5",
                    "input_tokens": 200,
                    "output_tokens": 20,
                },
            ]
        )
    )
    assert result["status"] == "estimated"
    assert result["requests"][0]["billed"] is None
    assert result["total"] == pytest.approx(0.0003)
    assert any("no refusal category" in warning for warning in result["warnings"])


def test_output_before_a_decline_bills_that_models_input_and_all_loop_iterations() -> None:
    result = price_recorded_usage(
        _claude_iterations(
            [
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                },
                {
                    "type": "message",
                    "model": "claude-sonnet-5-5",
                    "input_tokens": 200,
                    "output_tokens": 0,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-haiku-4-5",
                    "input_tokens": 200,
                    "output_tokens": 20,
                },
            ]
        )
    )
    assert result["total"] == pytest.approx(0.0037)
    assert result["complete"]


def test_final_zero_output_refusal_uses_response_stop_details() -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "stop_reason": "refusal",
            "stop_details": {"category": "bio"},
            "usage": {"input_tokens": 1000, "output_tokens": 0},
        }
    )
    assert result["total"] == pytest.approx(0.002)
    assert result["requests"][0]["billed"] is True


@pytest.mark.parametrize("category", ["cyber", "general_harms", None])
def test_final_zero_output_refusal_in_unbilled_categories_has_zero_cost(
    category: str | None,
) -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "stop_reason": "refusal",
            "stop_details": {"category": category},
            "usage": {"input_tokens": 1000, "output_tokens": 0},
        }
    )
    assert result["tokens"]["input"] == 1000
    assert result["total"] == 0
    assert result["requests"][0]["billed"] is False
    assert result["complete"]


@pytest.mark.parametrize("details", [{}, {"explanation": "Declined"}])
def test_absent_refusal_category_is_an_explicit_unknown(details: dict[str, Any]) -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "stop_reason": "refusal",
            "stop_details": details,
            "usage": {"input_tokens": 1000, "output_tokens": 0},
        }
    )
    assert result["status"] == "estimated"
    assert result["requests"][0]["billed"] is None


def test_bedrock_priority_is_a_pricing_tier_even_for_anthropic_models() -> None:
    record = {
        "modelId": "global.anthropic.claude-sonnet-5-5",
        "serviceTier": {"type": "priority"},
        "usage": {"inputTokens": 100, "outputTokens": 10},
    }
    with pytest.raises(ValueError, match="service tier 'priority' requires --fast"):
        price_recorded_usage(record, platform="bedrock")
    with pytest.raises(ValueError, match="Fast|fast|Priority|priority"):
        price_recorded_usage(record, platform="bedrock", fast=True)


def test_terminal_iteration_can_reuse_matching_top_level_ttl_details() -> None:
    record = _claude_iterations(
        [
            {
                "type": "message",
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_creation_input_tokens": 500,
                "cache_creation": None,
            },
        ]
    )
    record["usage"].update(
        cache_creation_input_tokens=500,
        cache_creation={"ephemeral_1h_input_tokens": 500},
    )
    result = price_recorded_usage(record)
    assert result["tokens"]["cache_write_1h"] == 500
    assert result["tokens"]["cache_write_5m"] == 0
    assert result["complete"]


def test_unknown_billable_iteration_is_never_silently_discarded() -> None:
    record = _claude_iterations(
        [
            {
                "type": "message",
                "model": "unknown-model",
                "input_tokens": 1000,
                "output_tokens": 100,
            },
            {
                "type": "fallback_message",
                "model": "claude-haiku-4-5",
                "input_tokens": 200,
                "output_tokens": 20,
            },
        ]
    )
    with pytest.raises(ValueError, match="record 1:.*unknown model"):
        price_recorded_usage(record)


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "unknown", "input_tokens": 100, "output_tokens": 10},
        {"type": "message", "model": True, "input_tokens": 100, "output_tokens": 10},
        {"type": "message", "input_tokens": 100},
    ],
)
def test_invalid_iterations_fail_instead_of_using_parent_aggregate(entry: dict[str, Any]) -> None:
    record = {
        "model": "claude-sonnet-5-5",
        "usage": {"input_tokens": 100, "output_tokens": 10, "iterations": [entry]},
    }
    with pytest.raises(ValueError, match="record 1"):
        price_recorded_usage(record)


def test_native_nullable_cache_details_and_counters_are_absent_usage() -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_creation": None,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
        }
    )
    assert result["total"] == pytest.approx(0.0003)
    assert result["complete"]


def test_openai_nullable_details_are_reported_as_missing_cache_evidence() -> None:
    result = price_recorded_usage(
        {
            "model": "gpt-4.1",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": None,
                "completion_tokens_details": None,
            },
        },
        platform="openai",
    )
    assert result["status"] == "estimated"
    assert any("cache-read counter missing" in warning for warning in result["warnings"])


def test_null_cache_total_does_not_hide_a_present_native_ttl_breakdown() -> None:
    result = price_recorded_usage(
        {
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_creation_input_tokens": None,
                "cache_creation": {"ephemeral_1h_input_tokens": 500},
            },
        }
    )
    assert result["tokens"]["cache_write_1h"] == 500
    assert result["total"] == pytest.approx(0.0023)


@pytest.mark.parametrize(
    "model,platform,usage",
    [
        (
            "gpt-4.1",
            "openai",
            {
                "input_tokens": 1000,
                "output_tokens": 100,
                "prompt_tokens": 10,
                "completion_tokens": 1,
            },
        ),
        (
            "claude-sonnet-5-5",
            "bedrock",
            {"input_tokens": 1000, "output_tokens": 100, "inputTokens": 10, "outputTokens": 1},
        ),
    ],
)
def test_mixed_schemas_are_rejected_instead_of_selecting_the_cheaper_counts(
    model: str, platform: str, usage: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="mixes incompatible token counter schemas"):
        price_recorded_usage(usage, model=model, platform=platform)


def test_legacy_converse_cache_counter_aliases_are_priced_and_conflicts_rejected() -> None:
    record = {
        "modelId": "global.anthropic.claude-sonnet-5-5",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 10,
            "cacheReadInputTokenCount": 1000,
            "cacheWriteInputTokenCount": 500,
            "cacheDetails": [{"ttl": "1h", "inputTokens": 500}],
        },
    }
    result = price_recorded_usage(record, platform="bedrock")
    assert result["tokens"]["input"] == 1600
    assert result["total"] == pytest.approx(0.0025)
    record["usage"]["cacheReadInputTokens"] = 999
    with pytest.raises(ValueError, match="conflicting usage counters"):
        price_recorded_usage(record, platform="bedrock")


def test_malformed_refusal_category_is_reported_as_invalid_usage() -> None:
    with pytest.raises(ValueError, match="refusal category must be a string or null"):
        price_recorded_usage(
            {
                "model": "claude-sonnet-5-5",
                "stop_reason": "refusal",
                "stop_details": {"category": []},
                "usage": {"input_tokens": 100, "output_tokens": 0},
            }
        )


def test_fallback_cannot_inherit_returned_speed_for_an_earlier_fast_capable_model() -> None:
    record = _claude_iterations(
        [
            {
                "type": "message",
                "model": "claude-opus-5",
                "input_tokens": 1000,
                "output_tokens": 100,
            },
            {
                "type": "fallback_message",
                "model": "claude-sonnet-5-5",
                "input_tokens": 200,
                "output_tokens": 20,
            },
        ]
    )
    record["usage"]["speed"] = "standard"
    with pytest.raises(ValueError, match="speed missing for earlier fallback model"):
        price_recorded_usage(record)
    record["usage"]["iterations"][0]["speed"] = "standard"
    assert price_recorded_usage(record)["total"] == pytest.approx(0.0081)


def test_explicit_mixed_fallback_speeds_fail_instead_of_repricing_one_attempt() -> None:
    record = _claude_iterations(
        [
            {
                "type": "message",
                "model": "claude-opus-5",
                "input_tokens": 1000,
                "output_tokens": 100,
                "speed": "fast",
            },
            {
                "type": "fallback_message",
                "model": "claude-sonnet-5-5",
                "input_tokens": 200,
                "output_tokens": 20,
            },
        ]
    )
    record["usage"]["speed"] = "standard"
    with pytest.raises(ValueError, match="requires --fast"):
        price_recorded_usage(record)
    with pytest.raises(ValueError, match="conflicts with --fast"):
        price_recorded_usage(record, fast=True)
