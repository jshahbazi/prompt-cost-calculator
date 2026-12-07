from __future__ import annotations

from pathlib import Path

import pytest

from prompt_cost.scenario import load
from prompt_cost.tokens import TokenCounter, estimate_tokens


def test_openai_auto_ignores_anthropic_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "intentionally-not-used")
    loaded = load(
        {"model": "gpt-5.4-mini", "tokenizer": "auto", "requests": [{"user": "hello"}]},
        Path.cwd(),
    )
    assert loaded.counter.method == "estimate"
    assert loaded.counter.provenance[0].startswith("OpenAI")


def test_bedrock_auto_has_no_network_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "intentionally-not-used")
    loaded = load(
        {
            "model": "global.anthropic.claude-sonnet-4-5-v1:0",
            "platform": "bedrock",
            "tokenizer": "auto",
            "requests": [{"user": "hello"}],
        },
        Path.cwd(),
    )
    assert loaded.counter.method == "estimate"
    assert loaded.counter.provenance[0].startswith("Bedrock")


@pytest.mark.parametrize("method", ["api", "vertex"])
def test_openai_rejects_anthropic_tokenizer(method: str) -> None:
    with pytest.raises(ValueError, match="OpenAI token counting"):
        TokenCounter(method, platform="openai", provider="openai")


def test_openai_estimate_does_not_apply_claude_inflation() -> None:
    from prompt_cost.pricing import resolve_model

    model = resolve_model("gpt-5.4-mini")
    assert estimate_tokens("x" * 400, model) == 100


def test_openai_custom_tools_are_local_json_estimates() -> None:
    loaded = load(
        {
            "model": "gpt-5.4-mini",
            "tokenizer": "auto",
            "context": {"tools": [{"name": "lookup", "description": "Find a value"}]},
            "requests": [{"user": "hello"}],
        },
        Path.cwd(),
    )
    assert loaded.prefix[0].label == "tools"
    assert any("local JSON" in item for item in loaded.counter.provenance)


@pytest.mark.parametrize("builtin", ["bash", "text_editor"])
def test_openai_rejects_claude_builtin_tools(builtin: str) -> None:
    with pytest.raises(ValueError, match="built-in tools"):
        load(
            {
                "model": "gpt-5.4-mini",
                "context": {"builtin_tools": [builtin]},
                "requests": [{"user": "hello"}],
            },
            Path.cwd(),
        )


def test_openai_image_dimensions_require_supplied_tokens() -> None:
    with pytest.raises(ValueError, match=r"use \{tokens: N\}"):
        load(
            {
                "model": "gpt-5.4-mini",
                "context": {"system": {"image": "100x100"}},
                "requests": [{"user": "hello"}],
            },
            Path.cwd(),
        )


@pytest.mark.parametrize(
    ("model", "platform"),
    [
        ("global.anthropic.claude-sonnet-4-5-v1:0", "bedrock"),
        ("us.openai.gpt-5.6-sol", "bedrock"),
        ("openai.gpt-5.6-sol", "bedrock"),
    ],
)
def test_bedrock_raw_profiles_select_bedrock(model: str, platform: str) -> None:
    loaded = load({"model": model, "requests": [{"user": "hello"}]}, Path.cwd())
    assert loaded.settings.platform == platform


def test_explicit_openai_platform_is_not_clobbered_by_gpt_oss() -> None:
    with pytest.raises(ValueError, match="OpenAI API price list"):
        load(
            {"model": "gpt-oss-20b", "platform": "openai", "requests": [{"user": "hello"}]},
            Path.cwd(),
        )


@pytest.mark.parametrize(
    "model, input_rate, output_rate",
    [
        ("anthropic.claude-haiku-4-5-20251001-v1:0", 1.1, 5.5),
        ("openai.gpt-5.6-sol", 5.5, 33),
    ],
)
def test_bare_bedrock_ids_use_in_region_prices(
    model: str, input_rate: float, output_rate: float
) -> None:
    from prompt_cost.pricing import provider_rates

    loaded = load({"model": model, "requests": [{"user": "hello"}]}, Path.cwd())
    settings = loaded.settings
    assert settings.platform == "bedrock"
    assert settings.endpoint == "regional"
    rates = provider_rates(settings.model, settings.platform, settings.endpoint, settings.region)
    assert rates.input == pytest.approx(input_rate)
    assert rates.output == pytest.approx(output_rate)


def test_bare_bedrock_id_rejects_conflicting_route() -> None:
    with pytest.raises(ValueError, match="contradicts explicit endpoint"):
        load(
            {
                "model": "openai.gpt-5.6-sol",
                "endpoint": "global",
                "requests": [{"user": "hello"}],
            },
            Path.cwd(),
        )


def test_unaudited_bedrock_profile_never_uses_first_party_pricing() -> None:
    with pytest.raises(ValueError, match="Bedrock endpoint"):
        load(
            {
                "model": "us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0",
                "requests": [{"user": "hello"}],
            },
            Path.cwd(),
        )
