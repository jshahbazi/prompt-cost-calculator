"""Compare standard token costs for one text prompt across provider routes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prompt_cost.pricing import cache_policy, resolve_model, uses_long_context
from prompt_cost.sim import Settings, price_usage, unit_rates
from prompt_cost.tokens import estimate_tokens_from_length


@dataclass(frozen=True)
class _Target:
    platform: str
    platform_name: str
    model: str
    context_window: int | None
    max_input: int | None = None
    max_output: int | None = None
    cache_minimum: int | None = None


# Standard text limits, verified December 10, 2026. Gemini publishes separate
# input and output limits. The other windows cover the entire request.
_TARGETS = (
    # platform.claude.com/docs/en/models/sonnet-5-5/overview
    # platform.claude.com/docs/en/models/haiku-5-5/overview
    _Target("anthropic", "Anthropic", "claude-sonnet-5-5", 1_000_000, max_output=128_000),
    _Target("anthropic", "Anthropic", "claude-haiku-5-5", 1_000_000, max_output=128_000),
    # developers.openai.com/api/docs/models/gpt-6.2-sol
    # developers.openai.com/api/docs/models/gpt-6-luna
    _Target("openai", "OpenAI", "gpt-6.2-sol", 1_050_000, 922_000, 128_000),
    _Target("openai", "OpenAI", "gpt-6-luna", 1_050_000, max_output=128_000),
    # ai.google.dev/gemini-api/docs/models/gemini-3.1-pro-preview
    # ai.google.dev/gemini-api/docs/caching
    _Target(
        "gemini",
        "Gemini API",
        "gemini-3.1-pro-preview",
        None,
        max_input=1_048_576,
        max_output=65_536,
        cache_minimum=4_096,
    ),
    # docs.grok.com/developers/grok-4-7
    _Target("xai", "xAI", "grok-4.7", 500_000),
    # docs.subq.ai/using-the-api/models/
    _Target("subq", "SubQ", "subq-savant-1.4", 4_000_000),
    # docs.cloud.google.com/gemini/platform/models/partner-models/claude/sonnet-5-5
    _Target("vertex", "Google Vertex AI", "claude-sonnet-5-5", 1_000_000, max_output=128_000),
    # docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
    _Target("bedrock", "Amazon Bedrock", "claude-sonnet-5-5", 1_000_000, max_output=128_000),
)


def _fits(target: _Target, input_tokens: int, output_tokens: int) -> str | None:
    if target.max_input is not None and input_tokens > target.max_input:
        return f"Above the {target.max_input:,}-token input limit."
    if target.max_output is not None and output_tokens > target.max_output:
        return f"Above the {target.max_output:,}-token output limit."
    if target.context_window is not None and input_tokens + output_tokens > target.context_window:
        return f"Input and output exceed the {target.context_window:,}-token context window."
    return None


def _comparison_row(
    target: _Target, count: int, output: int, *, input_is_estimated: bool
) -> dict[str, Any]:
    model = resolve_model(target.model)
    platform = target.platform
    input_tokens = estimate_tokens_from_length(count, model) if input_is_estimated else count
    unavailable = _fits(target, input_tokens, output)
    row: dict[str, Any] = {
        "platform": platform,
        "platform_name": target.platform_name,
        "model": model.model_id,
        "name": model.name,
        "input_tokens": input_tokens,
        "output_tokens": output,
        "context_window": target.context_window,
        "max_input": target.max_input,
        "max_output": target.max_output,
        "long_context": uses_long_context(model, platform, input_tokens),
        "unavailable_reason": unavailable,
        "cache_unavailable_reason": None,
        "uncached_cost": None,
        "cached_cost": None,
    }
    if unavailable is not None:
        return row

    row["uncached_cost"] = price_usage(
        model, platform=platform, uncached=input_tokens, output=output
    )
    minimum = target.cache_minimum or cache_policy(model, platform).min_cacheable
    if input_tokens < minimum:
        row["cache_unavailable_reason"] = f"Cache hits require at least {minimum:,} input tokens."
    elif (
        unit_rates(model, Settings(model, platform=platform), total_input=input_tokens)[
            "cache-read"
        ]
        is None
    ):
        row["cache_unavailable_reason"] = "No published cache-read rate for this route and tier."
    else:
        row["cached_cost"] = price_usage(model, platform=platform, read=input_tokens, output=output)
    return row


def compare(body: dict[str, Any]) -> dict[str, Any]:
    prompt = body.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        count = len(prompt)
        input_is_estimated = True
    elif isinstance(prompt, dict) and prompt.keys() in ({"tokens"}, {"characters"}):
        key, count = next(iter(prompt.items()))
        if type(count) is not int or count < 1:
            raise ValueError(f"prompt.{key} must be a positive integer")
        # JavaScript can represent this many characters exactly in the JSON payload.
        if key == "characters" and count > (1 << 53) - 1:
            raise ValueError("prompt.characters exceeds the supported range")
        input_is_estimated = key == "characters"
    else:
        raise ValueError("prompt is required as non-blank text, {characters: N}, or {tokens: N}")
    output = body.get("output_tokens", 500)
    if type(output) is not int or output < 0:
        raise ValueError("output_tokens must be a nonnegative integer")
    return {
        "ok": True,
        "input_is_estimated": input_is_estimated,
        "rows": [
            _comparison_row(target, count, output, input_is_estimated=input_is_estimated)
            for target in _TARGETS
        ],
    }
