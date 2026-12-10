"""Provider-native usage and exact-token estimates at pricing boundaries."""

from pathlib import Path
from typing import Any

import pytest

from prompt_cost.pricing import resolve_model
from prompt_cost.scenario import load
from prompt_cost.sim import Settings, simulate, unit_rates
from prompt_cost.usage import price_recorded_usage

_PRICING_CASES = [
    pytest.param("gemini", "gemini-3.1-pro-preview", 199_999, 2, 0.20, 12, id="gemini-below"),
    pytest.param("gemini", "gemini-3.1-pro-preview", 200_000, 2, 0.20, 12, id="gemini-at"),
    pytest.param("gemini", "gemini-3.1-pro-preview", 200_001, 4, 0.40, 18, id="gemini-above"),
    pytest.param("xai", "grok-4.7", 199_999, 2, 0.50, 6, id="grok-below"),
    pytest.param("xai", "grok-4.7", 200_000, 4, 1.00, 12, id="grok-at"),
    pytest.param("xai", "grok-4.7", 200_001, 4, 1.00, 12, id="grok-above"),
    pytest.param("subq", "subq-savant-1.4", 10_000, 0.10, 0.01, 0.50, id="savant-short"),
    pytest.param("subq", "subq-savant-1.4", 3_999_000, 0.10, 0.01, 0.50, id="savant-long"),
]

_CACHED = 4096
_VISIBLE = 125
_REASONING = 375
_OUTPUT = _VISIBLE + _REASONING


def _record(platform: str, model: str, prompt: int) -> dict[str, Any]:
    if platform == "gemini":
        return {
            "modelVersion": model,
            "usageMetadata": {
                "promptTokenCount": prompt,
                "cachedContentTokenCount": _CACHED,
                "candidatesTokenCount": _VISIBLE,
                "thoughtsTokenCount": _REASONING,
                "totalTokenCount": prompt + _OUTPUT,
            },
        }
    return {
        "model": model,
        "usage": {
            "prompt_tokens": prompt,
            "prompt_tokens_details": {"cached_tokens": _CACHED},
            # Grok Chat separates reasoning from visible completion tokens.
            "completion_tokens": _VISIBLE if platform == "xai" else _OUTPUT,
            "completion_tokens_details": {"reasoning_tokens": _REASONING},
            "total_tokens": prompt + _OUTPUT,
        },
    }


@pytest.mark.parametrize("platform,model,prompt,input_rate,cached_rate,output_rate", _PRICING_CASES)
def test_estimate_and_unit_rates_at_context_boundary(
    platform: str,
    model: str,
    prompt: int,
    input_rate: float,
    cached_rate: float,
    output_rate: float,
    tmp_path: Path,
) -> None:
    loaded = load(
        {
            "platform": platform,
            "model": model,
            "requests": [
                {
                    "user": {"tokens": prompt},
                    "output_tokens": _VISIBLE,
                    "thinking_tokens": _REASONING,
                }
            ],
        },
        tmp_path,
    )
    [row] = simulate(loaded.prefix, loaded.requests, loaded.settings).rows
    assert row.total_input == prompt
    assert row.cost["input"] == pytest.approx(prompt * input_rate / 1_000_000)
    assert row.cost["output"] == pytest.approx(_OUTPUT * output_rate / 1_000_000)
    unit = unit_rates(loaded.settings.model, loaded.settings, total_input=prompt)
    assert unit["input"] == pytest.approx(input_rate)
    assert unit["cache-read"] == pytest.approx(cached_rate)
    assert unit["output"] == pytest.approx(output_rate)


@pytest.mark.parametrize("platform,model,prompt,input_rate,cached_rate,output_rate", _PRICING_CASES)
def test_recorded_usage_prices_whole_request_using_total_prompt_length(
    platform: str,
    model: str,
    prompt: int,
    input_rate: float,
    cached_rate: float,
    output_rate: float,
) -> None:
    result = price_recorded_usage(_record(platform, model, prompt), platform=platform)
    assert result["tokens"]["input"] == prompt
    assert result["tokens"]["uncached"] == prompt - _CACHED
    assert result["tokens"]["cache_read"] == _CACHED
    assert result["tokens"]["output"] == _OUTPUT
    assert result["tokens"]["reasoning"] == _REASONING
    cost = result["cost"]
    assert cost["input"] == pytest.approx((prompt - _CACHED) * input_rate / 1_000_000)
    assert cost["cache_read"] == pytest.approx(_CACHED * cached_rate / 1_000_000)
    assert cost["output"] == pytest.approx(_OUTPUT * output_rate / 1_000_000)
    assert result["total"] == pytest.approx(
        ((prompt - _CACHED) * input_rate + _CACHED * cached_rate + _OUTPUT * output_rate)
        / 1_000_000
    )


def test_grok_responses_output_includes_reasoning() -> None:
    result = price_recorded_usage(
        {
            "model": "grok-4.7",
            "usage": {
                "input_tokens": 200_000,
                "input_tokens_details": {"cached_tokens": _CACHED},
                "output_tokens": _OUTPUT,
                "output_tokens_details": {"reasoning_tokens": _REASONING},
                "total_tokens": 200_000 + _OUTPUT,
            },
        },
        platform="xai",
    )
    assert result["tokens"]["output"] == _OUTPUT
    assert result["tokens"]["reasoning"] == _REASONING
    assert result["cost"]["output"] == pytest.approx(_OUTPUT * 12 / 1_000_000)


def test_gemini_rejects_unpriced_service_tier_in_native_usage() -> None:
    record = _record("gemini", "gemini-3.1-pro-preview", 200_001)
    record["usageMetadata"]["serviceTier"] = {"type": "flex"}
    with pytest.raises(ValueError, match="service tier 'flex' has no supported token price"):
        price_recorded_usage(record, platform="gemini")


@pytest.mark.parametrize(
    "platform,model,prompt,input_rate,cached_rate,output_rate",
    [
        ("gemini", "gemini-3.1-pro-preview", 199_999, 1, 0.20, 6),
        ("gemini", "gemini-3.1-pro-preview", 200_000, 1, 0.20, 6),
        ("gemini", "gemini-3.1-pro-preview", 200_001, 2, 0.40, 9),
        ("xai", "grok-4.7", 199_999, 1.6, 0.40, 4.8),
        ("xai", "grok-4.7", 200_000, 3.2, 0.80, 9.6),
        ("xai", "grok-4.7", 200_001, 3.2, 0.80, 9.6),
    ],
)
def test_batch_rates_follow_provider_context_boundary(
    platform: str,
    model: str,
    prompt: int,
    input_rate: float,
    cached_rate: float,
    output_rate: float,
) -> None:
    resolved = resolve_model(model)
    settings = Settings(resolved, platform=platform, caching="none", batch=True)
    rates = unit_rates(resolved, settings, total_input=prompt)
    assert rates["input"] == pytest.approx(input_rate)
    assert rates["cache-read"] == pytest.approx(cached_rate)
    assert rates["output"] == pytest.approx(output_rate)
