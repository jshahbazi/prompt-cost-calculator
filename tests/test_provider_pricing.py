"""Published provider prices, route availability, and cache capabilities."""

import pytest

from prompt_cost.pricing import (
    ProviderRates,
    cache_policy,
    default_model,
    model_endpoint,
    platform_models,
    platform_problems,
    provider_rates,
    resolve_model,
)


def test_openai_modern_standard_cached_write_and_long_context_boundary():
    model = resolve_model("gpt-6.1-sol")
    assert provider_rates(model, "openai", total_input=271_999) == ProviderRates(2, 10, 0.1, 2.5)
    assert provider_rates(model, "openai", total_input=272_000) == ProviderRates(2, 10, 0.1, 2.5)
    assert provider_rates(model, "openai", total_input=272_001) == ProviderRates(4, 15, 0.2, 5)
    assert provider_rates(model, "openai", batch=True, total_input=272_001) == ProviderRates(
        2, 7.5, 0.1, 2.5
    )
    assert provider_rates(model, "openai", fast=True, total_input=272_001) == ProviderRates(
        8, 30, 0.4, 10
    )
    sol = resolve_model("gpt-5.6-sol")
    assert provider_rates(sol, "openai") == ProviderRates(5, 30, 0.5, 6.25)
    assert provider_rates(sol, "openai", total_input=272_001) == ProviderRates(10, 45, 1, 12.5)


@pytest.mark.parametrize(
    "model_id, rates",
    [
        ("gpt-6.2-astra", ProviderRates(8, 40, 0.4, 10)),
        ("gpt-6.2-sol", ProviderRates(2, 10, 0.1, 2.5)),
        ("gpt-6.1-terra", ProviderRates(1, 5, 0.05, 1.25)),
        ("gpt-6-astra", ProviderRates(10, 50, 1, 12.5)),
        ("gpt-6-luna", ProviderRates(0.1, 0.5, 0.01, 0.125)),
        ("gpt-6-sol", ProviderRates(2, 10, 0.2, 2.5)),
        ("gpt-5.6-sol", ProviderRates(5, 30, 0.5, 6.25)),
        ("gpt-5.6-terra", ProviderRates(2, 12, 0.2, 2.5)),
        ("gpt-5.6-luna", ProviderRates(0.2, 1.2, 0.02, 0.25)),
        ("gpt-5.5", ProviderRates(5, 30, 0.5, None)),
        ("gpt-5.4", ProviderRates(2.5, 15, 0.25, None)),
        ("gpt-5.3-codex", ProviderRates(1.75, 14, 0.175, None)),
        ("gpt-4.1", ProviderRates(2, 8, 0.5, None)),
        ("gpt-4o-mini", ProviderRates(0.15, 0.6, 0.075, None)),
        ("o3", ProviderRates(2, 8, 0.5, None)),
        ("o4-mini", ProviderRates(1.1, 4.4, 0.275, None)),
    ],
)
def test_openai_published_standard_rates(model_id, rates):
    assert provider_rates(resolve_model(model_id), "openai") == rates


def test_legacy_batch_cache_rates_are_not_invented():
    assert provider_rates(resolve_model("gpt-4.1"), "openai", batch=True) == ProviderRates(
        1, 4, None, None
    )
    # Preserve the published rounded short-context cell, not a generic /2 rule.
    assert provider_rates(resolve_model("gpt-5.4"), "openai", batch=True).cache_read == 0.13
    with pytest.raises(ValueError, match="long-context fast"):
        provider_rates(resolve_model("gpt-5.5"), "openai", fast=True, total_input=272_001)
    with pytest.raises(ValueError, match="no published batch"):
        provider_rates(resolve_model("gpt-5.3-codex"), "openai", batch=True)


def test_openai_snapshot_with_different_price_resolves_before_stripping_date():
    old = resolve_model("gpt-4o-2024-05-13")
    assert old.model_id == "gpt-4o-2024-05-13"
    assert provider_rates(old, "openai") == ProviderRates(5, 15, None, None)
    assert resolve_model("gpt-4o-2024-08-06").model_id == "gpt-4o"


@pytest.mark.parametrize(
    "spelling, expected",
    [
        ("global.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
        ("eu.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
        ("apac.anthropic.claude-sonnet-4-20250514-v1:0", "claude-sonnet-4-0"),
        ("global.openai.gpt-6-sol", "gpt-6-sol"),
        ("us.openai.gpt-6.1-sol", "gpt-6.1-sol"),
        ("openai.gpt-oss-120b-1:0", "gpt-oss-120b"),
        ("gpt-5.3-codex-2026-02-24", "gpt-5.3-codex"),
    ],
)
def test_provider_model_ids(spelling, expected):
    assert resolve_model(spelling).model_id == expected


@pytest.mark.parametrize(
    "spelling, endpoint",
    [
        ("anthropic.claude-haiku-4-5-20251001-v1:0", "regional"),
        ("openai.gpt-5.6-sol", "regional"),
        ("global.openai.gpt-5.6-sol", "global"),
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", "us-gov"),
        ("claude-sonnet-4-5", None),
    ],
)
def test_bedrock_model_endpoint_preserves_bare_and_unaudited_routes(spelling, endpoint):
    assert model_endpoint(spelling) == endpoint


def test_bedrock_claude_routes_have_independent_published_rates():
    model = resolve_model("claude-opus-5-5")
    assert provider_rates(model, "bedrock", "global") == ProviderRates(4, 20, 0.2, None, 5, 8)
    assert provider_rates(model, "bedrock", "us") == ProviderRates(4.4, 22, 0.22, None, 5.5, 8.8)
    assert provider_rates(model, "bedrock", "regional") == ProviderRates(
        4.4, 22, 0.22, None, 5.5, 8.8
    )
    with pytest.raises(ValueError, match="batch"):
        provider_rates(model, "bedrock", "global", batch=True)


def test_bedrock_sonnet4_global_accepts_ohio_source_region():
    model = resolve_model("claude-sonnet-4-0")
    assert provider_rates(model, "bedrock", "global", "us-east-2") == ProviderRates(
        3, 15, 0.3, None, 3.75, None
    )


def test_bedrock_new_sonnet_is_global_only():
    model = resolve_model("claude-sonnet-5-5")
    assert provider_rates(model, "bedrock").input == 2
    for endpoint in ("us", "regional"):
        with pytest.raises(ValueError, match="price/availability"):
            provider_rates(model, "bedrock", endpoint)


def test_bedrock_legacy_geo_price_is_not_assumed_to_have_10_percent_fee():
    model = resolve_model("claude-opus-4-1")
    assert provider_rates(model, "bedrock", "us") == ProviderRates(15, 75, 1.5, None, 18.75, None)


def test_bedrock_batch_does_not_offer_prompt_caching():
    model = resolve_model("claude-sonnet-4-6")
    assert provider_rates(model, "bedrock", "us", batch=True) == ProviderRates(
        1.65, 8.25, None, None
    )


def test_bedrock_long_context_with_missing_price_data_is_rejected():
    model = resolve_model("claude-sonnet-4-6")
    assert provider_rates(model, "bedrock", total_input=199_999).input == 3
    assert provider_rates(model, "bedrock", total_input=200_000).input == 3
    with pytest.raises(ValueError, match="long-context rates"):
        provider_rates(model, "bedrock", total_input=200_001)


def test_bedrock_openai_routes_and_full_request_long_context():
    model = resolve_model("gpt-5.6-sol")
    short = ProviderRates(5, 30, 0.5, 6.25)
    assert provider_rates(model, "bedrock", "global", total_input=271_999) == short
    assert provider_rates(model, "bedrock", "global", total_input=272_000) == short
    global_rates = provider_rates(model, "bedrock", "global", total_input=272_001)
    assert global_rates == ProviderRates(10, 45, 1, 12.5)
    us_rates = provider_rates(model, "bedrock", "us", total_input=272_001)
    assert us_rates.input == pytest.approx(11)
    assert us_rates.output == pytest.approx(49.5)
    assert us_rates.cache_read == pytest.approx(1.1)
    assert us_rates.cache_write == pytest.approx(13.75)
    with pytest.raises(ValueError, match="batch inference"):
        provider_rates(model, "bedrock", batch=True)


def test_bedrock_61_global_reference_does_not_imply_a_supported_route():
    model = resolve_model("gpt-6.1-sol")
    with pytest.raises(ValueError, match="price/availability"):
        provider_rates(model, "bedrock", "global")
    rates = provider_rates(model, "bedrock", "us")
    assert rates.input == pytest.approx(2.2)
    assert rates.cache_read == pytest.approx(0.11)
    assert not cache_policy(model, "bedrock").simulated


def test_oss_is_bedrock_only_and_regional_without_cache():
    model = resolve_model("gpt-oss-20b")
    assert provider_rates(model, "bedrock", "regional") == ProviderRates(0.07, 0.3, None, None)
    assert provider_rates(model, "bedrock", "regional", batch=True) == ProviderRates(
        0.035, 0.15, None, None
    )
    with pytest.raises(ValueError, match="OpenAI API price list"):
        provider_rates(model, "openai")
    with pytest.raises(ValueError, match="price/availability"):
        provider_rates(model, "bedrock", "global")


def test_cache_capabilities_are_platform_specific():
    model = resolve_model("claude-opus-4-7")
    assert cache_policy(model, "anthropic").min_cacheable == 2048
    assert cache_policy(model, "bedrock").min_cacheable == 4096
    assert cache_policy(resolve_model("claude-opus-4-1"), "bedrock").ttls == ("5m",)
    assert cache_policy(resolve_model("gpt-6-sol"), "openai").ttls == ("30m",)
    assert not cache_policy(resolve_model("gpt-5.4"), "openai").simulated
    assert not cache_policy(resolve_model("gpt-oss-120b"), "bedrock").simulated


def test_supported_models_are_filtered_by_provider_route_and_region():
    openai = {model.model_id for model in platform_models("openai")}
    assert "gpt-6.1-sol" in openai
    assert "claude-opus-5" not in openai
    assert "gpt-oss-120b" not in openai
    global_bedrock = {model.model_id for model in platform_models("bedrock")}
    assert "claude-sonnet-5-5" in global_bedrock
    assert "gpt-6.1-sol" not in global_bedrock
    regional_ohio = {
        model.model_id for model in platform_models("bedrock", "regional", "us-east-2")
    }
    assert "gpt-oss-120b" in regional_ohio
    assert "gpt-6.1-sol" not in regional_ohio
    errors, _ = platform_problems(resolve_model("gpt-6-sol"), "anthropic", "global")
    assert errors
    with pytest.raises(ValueError, match="not audited"):
        provider_rates(resolve_model("gpt-6-sol"), "bedrock", region="eu-west-1")


def test_default_models_and_route_extraction():
    assert default_model("openai") == "gpt-6.1-sol"
    assert default_model("bedrock") == "claude-sonnet-5-5"
    assert default_model("vertex") == "claude-opus-5"
    assert model_endpoint("us.openai.gpt-6-sol") == "us"
    assert model_endpoint("apac.anthropic.claude-sonnet-4-20250514-v1:0") == "apac"
    assert model_endpoint("gpt-6-sol") is None


def test_latest_claude_models_are_catalogued():
    anthropic_ids = {model.model_id for model in platform_models("anthropic")}
    assert {"claude-fable-5-2", "claude-mythos-5-2", "claude-haiku-5-5"} <= anthropic_ids
    fable = resolve_model("claude-fable-5-2")
    assert (
        fable.input,
        fable.output,
        fable.cache_read,
        fable.fast_input,
        fable.fast_output,
    ) == (8, 40, 0.2, 16, 80)
    assert fable.min_cacheable == 512
    mythos = resolve_model("claude-mythos-5-2")
    assert (mythos.input, mythos.output, mythos.cache_read) == (8, 40, 0.2)
    haiku = resolve_model("claude-haiku-5-5")
    assert (haiku.input, haiku.output) == (0.1, 0.5)
    assert haiku.cache_read == pytest.approx(0.01)
    assert (haiku.long_context_threshold, haiku.long_input, haiku.long_output) == (
        100_000,
        0.5,
        2.5,
    )
    assert haiku.min_cacheable == 512
    assert haiku.keeps_prior_thinking


def test_vertex_latest_models_and_prompt_bands():
    global_ids = {model.model_id for model in platform_models("vertex", "global")}
    assert {"claude-fable-5-2", "claude-haiku-5-5"} <= global_ids
    europe = {model.model_id for model in platform_models("vertex", "europe-west1")}
    assert "claude-haiku-5-5" in europe
    assert "claude-haiku-5-5" not in {
        model.model_id for model in platform_models("vertex", "asia-east1")
    }


def test_bedrock_latest_claude_models_and_haiku_long_context():
    fable = resolve_model("claude-fable-5-2")
    assert provider_rates(fable, "bedrock", "global") == ProviderRates(
        8, 40, 0.2, None, 10, 16
    )
    assert provider_rates(fable, "bedrock", "us") == ProviderRates(
        8.8, 44, 0.22, None, 11, 17.6
    )
    haiku = resolve_model("claude-haiku-5-5")
    assert provider_rates(haiku, "bedrock", "global") == ProviderRates(
        0.1, 0.5, 0.01, None, 0.125, 0.2
    )
    # AWS publishes long-context SKUs at 5x; the trigger is > 100K (assumed).
    assert provider_rates(haiku, "bedrock", "global", total_input=99_999).input == 0.1
    assert provider_rates(haiku, "bedrock", "global", total_input=100_000).input == 0.1
    long = provider_rates(haiku, "bedrock", "global", total_input=100_001)
    assert long == ProviderRates(0.5, 2.5, 0.05, None, 0.625, 1.0)
    assert provider_rates(haiku, "bedrock", "regional", total_input=100_001).input == (
        pytest.approx(0.55)
    )


def test_bedrock_sonnet_55_cache_read_reduction():
    from prompt_cost.pricing import _BEDROCK_CLAUDE_GEO

    model = resolve_model("claude-sonnet-5-5")
    assert provider_rates(model, "bedrock", "global").cache_read == 0.1
    # The in-region row is published (50% cut) but no route uses it today.
    assert _BEDROCK_CLAUDE_GEO["claude-sonnet-5-5"][4] == pytest.approx(0.11)
