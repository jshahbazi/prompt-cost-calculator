"""Provider price books, transcribed from the public pricing pages.

Each provider section records its source and snapshot date. Update the tables
and their dates together when the public pages change. Provider-specific
availability and cache capabilities are kept alongside the published prices.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PRICING_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICING_AS_OF = "2026-12-07"
# Pre-output refusal billing categories, verified with the pricing snapshot:
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
ANTHROPIC_BILLED_REFUSAL_CATEGORIES = frozenset(
    {"bio", "frontier_llm", "reasoning_extraction"}
)

CACHE_WRITE_MULT = {"5m": 1.25, "1h": 2.0, "30m": 1.25}
TTL_SECONDS = {"5m": 300.0, "1h": 3600.0, "30m": 1800.0}
BATCH_MULT = 0.5
US_GEO_MULT = 1.1
WEB_SEARCH_USD = 10.0 / 1000
CODE_EXEC_USD_PER_HOUR = 0.05  # after 1,550 free org-hours/month
MANAGED_AGENT_USD_PER_HOUR = 0.08
TEXT_EDITOR_TOOL_TOKENS = 700


@dataclass(frozen=True)
class ModelPrice:
    model_id: str
    name: str
    input: float  # USD per million tokens
    output: float
    cache_read_mult: float = 0.1
    fast_input: float | None = None
    fast_output: float | None = None
    # inference_geo ("us" = 1.1x) exists on Claude 4.6 and later only.
    geo_supported: bool = True
    # Hidden tool-use system prompt added whenever tools are present.
    # None = not published for this model.
    tool_prompt_auto: int | None = None
    tool_prompt_any: int | None = None
    bash_tool_tokens: int | None = None
    # First-party prompt-length tier (e.g. Claude Haiku 5.5): requests whose
    # total input (cache reads and writes included) exceeds the threshold are
    # billed at long_input/long_output for every token.
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    min_cacheable: int = 1024
    # Claude 4.7+ tokenizer yields ~30% more tokens for the same text.
    new_tokenizer: bool = True
    # Newer models keep prior-turn thinking blocks in context, so thinking
    # tokens are re-billed as input on later turns.
    keeps_prior_thinking: bool = True
    notes: tuple[str, ...] = ()
    provider: str = "anthropic"

    def cache_write(self, ttl: str) -> float:
        return self.input * CACHE_WRITE_MULT[ttl]

    @property
    def cache_read(self) -> float:
        return self.input * self.cache_read_mult


_UNPUBLISHED_TOOL_PROMPT = (
    "tool-use system prompt size not published; using Claude Opus 5's 286/406"
)

MODELS: dict[str, ModelPrice] = {
    m.model_id: m
    for m in [
        ModelPrice(
            "claude-fable-5-2",
            "Claude Fable 5.2",
            8,
            40,
            cache_read_mult=0.025,
            fast_input=16,
            fast_output=80,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-mythos-5-2",
            "Claude Mythos 5.2",
            8,
            40,
            cache_read_mult=0.025,
            fast_input=16,
            fast_output=80,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-fable-5-1",
            "Claude Fable 5.1",
            10,
            50,
            cache_read_mult=0.025,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-mythos-5-1",
            "Claude Mythos 5.1",
            10,
            50,
            cache_read_mult=0.025,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-fable-5",
            "Claude Fable 5",
            10,
            50,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-mythos-5",
            "Claude Mythos 5",
            10,
            50,
            min_cacheable=512,
            notes=(_UNPUBLISHED_TOOL_PROMPT,),
        ),
        ModelPrice(
            "claude-opus-5-5",
            "Claude Opus 5.5",
            4,
            20,
            cache_read_mult=0.05,
            fast_input=8,
            fast_output=40,
            tool_prompt_auto=286,
            min_cacheable=512,
            notes=(
                "forced tool_choice any/tool returns 400 on this model",
                "min cacheable prefix assumed 512 (same as Claude Opus 5)",
            ),
        ),
        ModelPrice(
            "claude-opus-5",
            "Claude Opus 5",
            5,
            25,
            fast_input=10,
            fast_output=50,
            tool_prompt_auto=286,
            tool_prompt_any=406,
            bash_tool_tokens=325,
            min_cacheable=512,
        ),
        ModelPrice(
            "claude-opus-4-8",
            "Claude Opus 4.8",
            5,
            25,
            fast_input=10,
            fast_output=50,
            tool_prompt_auto=290,
            tool_prompt_any=410,
            bash_tool_tokens=325,
        ),
        ModelPrice(
            "claude-opus-4-7",
            "Claude Opus 4.7",
            5,
            25,
            tool_prompt_auto=675,
            tool_prompt_any=804,
            bash_tool_tokens=325,
            min_cacheable=2048,
        ),
        ModelPrice(
            "claude-opus-4-6",
            "Claude Opus 4.6",
            5,
            25,
            tool_prompt_auto=497,
            tool_prompt_any=589,
            bash_tool_tokens=244,
            min_cacheable=4096,
            new_tokenizer=False,
        ),
        ModelPrice(
            "claude-opus-4-5",
            "Claude Opus 4.5",
            5,
            25,
            geo_supported=False,
            tool_prompt_auto=496,
            tool_prompt_any=588,
            bash_tool_tokens=244,
            min_cacheable=4096,
            new_tokenizer=False,
        ),
        ModelPrice(
            "claude-opus-4-1",
            "Claude Opus 4.1",
            15,
            75,
            geo_supported=False,
            tool_prompt_auto=313,
            tool_prompt_any=315,
            bash_tool_tokens=244,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
        ModelPrice(
            "claude-opus-4-0",
            "Claude Opus 4",
            15,
            75,
            geo_supported=False,
            tool_prompt_auto=313,
            tool_prompt_any=315,
            bash_tool_tokens=244,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
        ModelPrice(
            "claude-sonnet-5", "Claude Sonnet 5", 2, 10, tool_prompt_auto=354, tool_prompt_any=474
        ),
        ModelPrice(
            "claude-sonnet-5-5",
            "Claude Sonnet 5.5",
            2,
            10,
            tool_prompt_auto=286,
            min_cacheable=512,
            notes=("forced tool_choice system prompt size not published; estimates use 406",),
        ),
        ModelPrice(
            "claude-sonnet-4-6",
            "Claude Sonnet 4.6",
            3,
            15,
            tool_prompt_auto=497,
            tool_prompt_any=589,
            bash_tool_tokens=244,
            new_tokenizer=False,
        ),
        ModelPrice(
            "claude-sonnet-4-5",
            "Claude Sonnet 4.5",
            3,
            15,
            geo_supported=False,
            tool_prompt_auto=496,
            tool_prompt_any=588,
            bash_tool_tokens=244,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
        ModelPrice(
            "claude-sonnet-4-0",
            "Claude Sonnet 4",
            3,
            15,
            geo_supported=False,
            tool_prompt_auto=313,
            tool_prompt_any=315,
            bash_tool_tokens=244,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
        ModelPrice(
            "claude-haiku-5-5",
            "Claude Haiku 5.5",
            0.1,
            0.5,
            tool_prompt_auto=286,
            tool_prompt_any=406,
            bash_tool_tokens=325,
            # Prompts over 100K input tokens (cache reads/writes included) are
            # billed at 5x: $0.50 input / $2.50 output per MTok.
            long_context_threshold=100_000,
            long_input=0.5,
            long_output=2.5,
            min_cacheable=512,
        ),
        ModelPrice(
            "claude-haiku-4-5",
            "Claude Haiku 4.5",
            1,
            5,
            geo_supported=False,
            tool_prompt_auto=496,
            tool_prompt_any=588,
            bash_tool_tokens=244,
            min_cacheable=4096,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
        ModelPrice(
            "claude-3-5-haiku",
            "Claude Haiku 3.5",
            0.8,
            4,
            geo_supported=False,
            tool_prompt_auto=264,
            tool_prompt_any=355,
            min_cacheable=2048,
            new_tokenizer=False,
            keeps_prior_thinking=False,
        ),
    ]
}

# --- Google Cloud Vertex AI -------------------------------------------------
# Partner-set prices, transcribed from VERTEX_PRICING_SOURCE. Every cell on the
# page equals the first-party rate x the endpoint multiplier, with the same
# cache (1.25x / 2x / read) and batch (0.5x) multipliers -- the page rounds
# some cells for display ($1.88 for $1.875). The exceptions are encoded below.
DIRECT_TOKEN_PLATFORMS = ("gemini", "xai", "subq")
PLATFORMS = ("anthropic", "vertex", "openai", "bedrock", *DIRECT_TOKEN_PLATFORMS)
VERTEX_PRICING_SOURCE = "https://cloud.google.com/model-garden/partner-models/pricing"
VERTEX_PRICING_AS_OF = "2026-12-07"
# Global = list price; every regional and multi-region endpoint is +10%.
VERTEX_ENDPOINT_MULT = {
    "global": 1.0,
    "us": 1.1,
    "eu": 1.1,
    "us-east5": 1.1,
    "europe-west1": 1.1,
    "asia-southeast1": 1.1,
    "asia-east1": 1.1,
}
_V5 = frozenset({"global", "us", "eu"})
_V45 = frozenset({"global", "us-east5", "europe-west1", "asia-southeast1"})
# Model -> endpoints whose price table lists it.
VERTEX_AVAILABILITY: dict[str, frozenset[str]] = {
    "claude-fable-5-2": _V5,
    "claude-opus-5-5": _V5,
    "claude-opus-5": _V5,
    "claude-sonnet-5": _V5,
    "claude-sonnet-5-5": _V5,
    "claude-fable-5-1": _V5,
    "claude-fable-5": _V5,
    "claude-opus-4-8": _V5,
    "claude-opus-4-7": _V5,
    "claude-opus-4-6": _V45,
    "claude-opus-4-5": _V45,
    "claude-sonnet-4-6": _V45,
    "claude-sonnet-4-5": _V45,
    "claude-haiku-4-5": frozenset({"global", "us-east5", "europe-west1", "asia-east1"}),
    "claude-haiku-5-5": frozenset({"global", "us", "eu", "europe-west1", "asia-southeast1"}),
}
# ">= 200K input tokens: all tokens (input and output) at long context rates."
# (input, output) per MTok at the global endpoint; cache rates scale from input.
VERTEX_LONG_CONTEXT = {
    "claude-sonnet-4-5": (6.0, 22.5),
    "claude-haiku-5-5": (0.5, 2.5),
}
# The column header says "> 200K" but the footnote says "longer than or equal
# to 200K"; the footnote wins. Claude Haiku 5.5 has its own 100K band (also
# "longer than or equal to"). The page prints no long-context batch rates, so
# batch requests over the threshold are assumed to get 50% off the long rates.
VERTEX_LONG_CONTEXT_THRESHOLD = 200_000
VERTEX_LONG_CONTEXT_THRESHOLDS = {"claude-haiku-5-5": 100_000}
# Batch input/output rates published out of line with the 50% rule. Opus 5.5
# global lists $2.50/$12.50 (the Opus 5 numbers) while its batch cache rows and
# the US tab ($2.20 = 1.1 x $2.00) imply $2.00/$10.00. Priced as published.
VERTEX_BATCH_OVERRIDES = {("claude-opus-5-5", "global"): (2.5, 12.5)}
# Other page errata (verified cell by cell on 2026-09-23), all priced
# by the rule above rather than as printed: Fable 5 on "us" prints Input twice
# and no Output (priced $55 = 1.1 x $50, as on "eu"); stray or mislabelled rows
# under Sonnet 4.5/4.6 and Opus 4.5 duplicate values of neighbouring rows.
# "Web Search Request: $10 per 1000 searches. Models Supported: ..."
VERTEX_WEB_SEARCH_MODELS = frozenset(
    {
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-6",
        "claude-opus-4-5",
        "claude-opus-4-6",
        "claude-sonnet-4-0",
        "claude-opus-4-0",
    }
)

# --- OpenAI and Amazon Bedrock ---------------------------------------------
OPENAI_PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
OPENAI_PRICING_AS_OF = "2026-12-07"
BEDROCK_PRICING_SOURCE = "https://aws.amazon.com/bedrock/pricing/"
BEDROCK_PRICING_AS_OF = "2026-12-07"
BEDROCK_MODEL_SOURCE = "https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html"
BEDROCK_CACHE_SOURCE = "https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html"
# The pricing-page placeholders were resolved against the September 30 USD
# meteredUnitMaps files, not the unrelated Claude first-party price book:
# https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/bedrockfoundationmodels/USD/current/bedrockfoundationmodels.json
# https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/bedrock/USD/current/bedrock.json


@dataclass(frozen=True)
class ProviderRates:
    """USD per million tokens; None means this billing dimension is unsupported."""

    input: float
    output: float
    cache_read: float | None
    cache_write: float | None
    write_5m: float | None = None
    write_1h: float | None = None


@dataclass(frozen=True)
class CachePolicy:
    min_cacheable: int
    ttls: tuple[str, ...]
    default_ttl: str
    simulated: bool = True


# Direct API list prices, verified 2026-12-10. Gemini batch discounts
# input/output, leaving cached input unchanged. Grok batch discounts all
# token categories. SubQ's limited-time launch promotion is excluded.
_DIRECT_PRICING_SOURCES = {
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-pro-preview",
    "xai": "https://docs.grok.com/developers/pricing",
    "subq": "https://docs.subq.ai/using-the-api/release-notes/",
}
_DIRECT_MODELS = {
    "gemini": ModelPrice(
        "gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview", 2.0, 12.0,
        long_context_threshold=200_000, long_input=4.0, long_output=18.0,
        geo_supported=False, new_tokenizer=False, keeps_prior_thinking=False,
        provider="gemini",
        notes=("Explicit cache storage fees are outside generation token pricing.",),
    ),
    "xai": ModelPrice(
        "grok-4.7", "Grok 4.7", 2.0, 6.0,
        cache_read_mult=0.25,
        long_context_threshold=200_000, long_input=4.0, long_output=12.0,
        geo_supported=False, new_tokenizer=False, keeps_prior_thinking=False,
        provider="xai",
    ),
    "subq": ModelPrice(
        "subq-savant-1.4", "SubQ Savant 1.4", 0.10, 0.50,
        geo_supported=False, new_tokenizer=False, keeps_prior_thinking=False,
        provider="subq",
        notes=("Flat list rates across the 4M-token context. Launch promotion excluded.",),
    ),
}
MODELS.update((model.model_id, model) for model in _DIRECT_MODELS.values())


def _openai_rates(
    input_rate: float,
    cached: float | None,
    write: float | None,
    output_rate: float,
) -> ProviderRates:
    return ProviderRates(input_rate, output_rate, cached, write)


# Columns: input, cached input, cache write, output. Prices are explicit per
# service tier: several older Batch models have no cached-input rate, and the
# GPT-5.4 short-context Batch cache-read cell is published as $0.13.


_OPENAI_STANDARD: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(8.0, 0.4, 10.0, 40.0),
    "gpt-6.2-sol": _openai_rates(2.0, 0.1, 2.5, 10.0),
    "gpt-6-astra": _openai_rates(10.0, 1.0, 12.5, 50.0),
    "gpt-6.1-sol": _openai_rates(2.0, 0.1, 2.5, 10.0),
    "gpt-6.1-terra": _openai_rates(1.0, 0.05, 1.25, 5.0),
    "gpt-6-luna": _openai_rates(0.1, 0.01, 0.125, 0.5),
    "gpt-6-sol": _openai_rates(2.0, 0.2, 2.5, 10.0),
    "gpt-5.6-sol": _openai_rates(5.0, 0.5, 6.25, 30.0),
    "gpt-5.6-terra": _openai_rates(2.0, 0.2, 2.5, 12.0),
    "gpt-5.6-luna": _openai_rates(0.2, 0.02, 0.25, 1.2),
    "gpt-5.5": _openai_rates(5.0, 0.5, None, 30.0),
    "gpt-5.5-pro": _openai_rates(30.0, None, None, 180.0),
    "gpt-5.4": _openai_rates(2.5, 0.25, None, 15.0),
    "gpt-5.4-mini": _openai_rates(0.75, 0.075, None, 4.5),
    "gpt-5.4-nano": _openai_rates(0.2, 0.02, None, 1.25),
    "gpt-5.4-pro": _openai_rates(30.0, None, None, 180.0),
    "gpt-5.2": _openai_rates(1.75, 0.175, None, 14.0),
    "gpt-5.2-pro": _openai_rates(21.0, None, None, 168.0),
    "gpt-5.1": _openai_rates(1.25, 0.125, None, 10.0),
    "gpt-5": _openai_rates(1.25, 0.125, None, 10.0),
    "gpt-5-mini": _openai_rates(0.25, 0.025, None, 2.0),
    "gpt-5-nano": _openai_rates(0.05, 0.005, None, 0.4),
    "gpt-5-pro": _openai_rates(15.0, None, None, 120.0),
    "gpt-4.1": _openai_rates(2.0, 0.5, None, 8.0),
    "gpt-4.1-mini": _openai_rates(0.4, 0.1, None, 1.6),
    "gpt-4.1-nano": _openai_rates(0.1, 0.025, None, 0.4),
    "gpt-4o": _openai_rates(2.5, 1.25, None, 10.0),
    "gpt-4o-2024-05-13": _openai_rates(5.0, None, None, 15.0),
    "gpt-4o-mini": _openai_rates(0.15, 0.075, None, 0.6),
    "o1": _openai_rates(15.0, 7.5, None, 60.0),
    "o1-pro": _openai_rates(150.0, None, None, 600.0),
    "o3-pro": _openai_rates(20.0, None, None, 80.0),
    "o3": _openai_rates(2.0, 0.5, None, 8.0),
    "o4-mini": _openai_rates(1.1, 0.275, None, 4.4),
    "o3-mini": _openai_rates(1.1, 0.55, None, 4.4),
    "gpt-5.3-codex": _openai_rates(1.75, 0.175, None, 14.0),
    "chat-latest": _openai_rates(5.0, 0.5, None, 30.0),
}

_OPENAI_STANDARD_LONG: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(16.0, 0.8, 20.0, 60.0),
    "gpt-6.2-sol": _openai_rates(4.0, 0.2, 5.0, 15.0),
    "gpt-6-astra": _openai_rates(20.0, 2.0, 25.0, 75.0),
    "gpt-6.1-sol": _openai_rates(4.0, 0.2, 5.0, 15.0),
    "gpt-6.1-terra": _openai_rates(2.0, 0.1, 2.5, 7.5),
    "gpt-6-luna": _openai_rates(0.2, 0.02, 0.25, 0.75),
    "gpt-6-sol": _openai_rates(4.0, 0.4, 5.0, 15.0),
    "gpt-5.6-sol": _openai_rates(10.0, 1.0, 12.5, 45.0),
    "gpt-5.6-terra": _openai_rates(4.0, 0.4, 5.0, 18.0),
    "gpt-5.6-luna": _openai_rates(0.4, 0.04, 0.5, 1.8),
    "gpt-5.5": _openai_rates(10.0, 1.0, None, 45.0),
    "gpt-5.5-pro": _openai_rates(60.0, None, None, 270.0),
    "gpt-5.4": _openai_rates(5.0, 0.5, None, 22.5),
    "gpt-5.4-pro": _openai_rates(60.0, None, None, 270.0),
}

_OPENAI_BATCH: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(4.0, 0.2, 5.0, 20.0),
    "gpt-6.2-sol": _openai_rates(1.0, 0.05, 1.25, 5.0),
    "gpt-6-astra": _openai_rates(5.0, 0.5, 6.25, 25.0),
    "gpt-6.1-sol": _openai_rates(1.0, 0.05, 1.25, 5.0),
    "gpt-6.1-terra": _openai_rates(0.5, 0.025, 0.625, 2.5),
    "gpt-6-luna": _openai_rates(0.05, 0.005, 0.0625, 0.25),
    "gpt-6-sol": _openai_rates(1.0, 0.1, 1.25, 5.0),
    "gpt-5.6-sol": _openai_rates(2.5, 0.25, 3.125, 15.0),
    "gpt-5.6-terra": _openai_rates(1.0, 0.1, 1.25, 6.0),
    "gpt-5.6-luna": _openai_rates(0.1, 0.01, 0.125, 0.6),
    "gpt-5.5": _openai_rates(2.5, 0.25, None, 15.0),
    "gpt-5.5-pro": _openai_rates(15.0, None, None, 90.0),
    "gpt-5.4": _openai_rates(1.25, 0.13, None, 7.5),
    "gpt-5.4-mini": _openai_rates(0.375, 0.0375, None, 2.25),
    "gpt-5.4-nano": _openai_rates(0.1, 0.01, None, 0.625),
    "gpt-5.4-pro": _openai_rates(15.0, None, None, 90.0),
    "gpt-5.2": _openai_rates(0.875, 0.0875, None, 7.0),
    "gpt-5.2-pro": _openai_rates(10.5, None, None, 84.0),
    "gpt-5.1": _openai_rates(0.625, 0.0625, None, 5.0),
    "gpt-5": _openai_rates(0.625, 0.0625, None, 5.0),
    "gpt-5-mini": _openai_rates(0.125, 0.0125, None, 1.0),
    "gpt-5-nano": _openai_rates(0.025, 0.0025, None, 0.2),
    "gpt-5-pro": _openai_rates(7.5, None, None, 60.0),
    "gpt-4.1": _openai_rates(1.0, None, None, 4.0),
    "gpt-4.1-mini": _openai_rates(0.2, None, None, 0.8),
    "gpt-4.1-nano": _openai_rates(0.05, None, None, 0.2),
    "gpt-4o": _openai_rates(1.25, None, None, 5.0),
    "gpt-4o-2024-05-13": _openai_rates(2.5, None, None, 7.5),
    "gpt-4o-mini": _openai_rates(0.075, None, None, 0.3),
    "o1": _openai_rates(7.5, None, None, 30.0),
    "o1-pro": _openai_rates(75.0, None, None, 300.0),
    "o3-pro": _openai_rates(10.0, None, None, 40.0),
    "o3": _openai_rates(1.0, None, None, 4.0),
    "o4-mini": _openai_rates(0.55, None, None, 2.2),
    "o3-mini": _openai_rates(0.55, None, None, 2.2),
}

_OPENAI_BATCH_LONG: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(8.0, 0.4, 10.0, 30.0),
    "gpt-6.2-sol": _openai_rates(2.0, 0.1, 2.5, 7.5),
    "gpt-6-astra": _openai_rates(10.0, 1.0, 12.5, 37.5),
    "gpt-6.1-sol": _openai_rates(2.0, 0.1, 2.5, 7.5),
    "gpt-6.1-terra": _openai_rates(1.0, 0.05, 1.25, 3.75),
    "gpt-6-luna": _openai_rates(0.1, 0.01, 0.125, 0.375),
    "gpt-6-sol": _openai_rates(2.0, 0.2, 2.5, 7.5),
    "gpt-5.6-sol": _openai_rates(5.0, 0.5, 6.25, 22.5),
    "gpt-5.6-terra": _openai_rates(2.0, 0.2, 2.5, 9.0),
    "gpt-5.6-luna": _openai_rates(0.2, 0.02, 0.25, 0.9),
    "gpt-5.5": _openai_rates(5.0, 0.5, None, 22.5),
    "gpt-5.4": _openai_rates(2.5, 0.25, None, 11.25),
    "gpt-5.4-pro": _openai_rates(30.0, None, None, 135.0),
}

_OPENAI_FAST: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(16.0, 0.8, 20.0, 80.0),
    "gpt-6.2-sol": _openai_rates(4.0, 0.2, 5.0, 20.0),
    "gpt-6-astra": _openai_rates(20.0, 2.0, 25.0, 100.0),
    "gpt-6.1-sol": _openai_rates(4.0, 0.2, 5.0, 20.0),
    "gpt-6.1-terra": _openai_rates(2.0, 0.1, 2.5, 10.0),
    "gpt-6-luna": _openai_rates(0.2, 0.02, 0.25, 1.0),
    "gpt-6-sol": _openai_rates(4.0, 0.4, 5.0, 20.0),
    "gpt-5.6-sol": _openai_rates(10.0, 1.0, 12.5, 60.0),
    "gpt-5.6-terra": _openai_rates(4.0, 0.4, 5.0, 24.0),
    "gpt-5.6-luna": _openai_rates(0.4, 0.04, 0.5, 2.4),
    "gpt-5.5": _openai_rates(12.5, 1.25, None, 75.0),
    "gpt-5.4": _openai_rates(5.0, 0.5, None, 30.0),
    "gpt-5.4-mini": _openai_rates(1.5, 0.15, None, 9.0),
    "gpt-5.2": _openai_rates(3.5, 0.35, None, 28.0),
    "gpt-5.1": _openai_rates(2.5, 0.25, None, 20.0),
    "gpt-5": _openai_rates(2.5, 0.25, None, 20.0),
    "gpt-5-mini": _openai_rates(0.45, 0.045, None, 3.6),
    "gpt-4.1": _openai_rates(3.5, 0.875, None, 14.0),
    "gpt-4.1-mini": _openai_rates(0.7, 0.175, None, 2.8),
    "gpt-4.1-nano": _openai_rates(0.2, 0.05, None, 0.8),
    "gpt-4o": _openai_rates(4.25, 2.125, None, 17.0),
    "gpt-4o-2024-05-13": _openai_rates(8.75, None, None, 26.25),
    "gpt-4o-mini": _openai_rates(0.25, 0.125, None, 1.0),
    "o3": _openai_rates(3.5, 0.875, None, 14.0),
    "o4-mini": _openai_rates(2.0, 0.5, None, 8.0),
    "gpt-5.3-codex": _openai_rates(3.5, 0.35, None, 28.0),
}

_OPENAI_FAST_LONG: dict[str, ProviderRates] = {
    "gpt-6.2-astra": _openai_rates(32.0, 1.6, 40.0, 120.0),
    "gpt-6.2-sol": _openai_rates(8.0, 0.4, 10.0, 30.0),
    "gpt-6-astra": _openai_rates(40.0, 4.0, 50.0, 150.0),
    "gpt-6.1-sol": _openai_rates(8.0, 0.4, 10.0, 30.0),
    "gpt-6.1-terra": _openai_rates(4.0, 0.2, 5.0, 15.0),
    "gpt-6-luna": _openai_rates(0.4, 0.04, 0.5, 1.5),
    "gpt-6-sol": _openai_rates(8.0, 0.8, 10.0, 30.0),
    "gpt-5.6-sol": _openai_rates(20.0, 2.0, 25.0, 90.0),
    "gpt-5.6-terra": _openai_rates(8.0, 0.8, 10.0, 36.0),
    "gpt-5.6-luna": _openai_rates(0.8, 0.08, 1.0, 3.6),
}

OPENAI_MODELS: dict[str, ModelPrice] = {
    key: ModelPrice(
        key,
        key.replace("gpt-", "GPT-", 1),
        rates.input,
        rates.output,
        cache_read_mult=(rates.cache_read / rates.input if rates.cache_read is not None else 0),
        fast_input=(_OPENAI_FAST[key].input if key in _OPENAI_FAST else None),
        fast_output=(_OPENAI_FAST[key].output if key in _OPENAI_FAST else None),
        geo_supported=False,
        tool_prompt_auto=0,
        tool_prompt_any=0,
        min_cacheable=1024,
        new_tokenizer=False,
        keeps_prior_thinking=False,
        provider="openai",
    )
    for key, rates in _OPENAI_STANDARD.items()
}
# Open-weight OpenAI models are offered through Bedrock, not the OpenAI API.
for _model_id, _input, _output in [
    ("gpt-oss-120b", 0.15, 0.60),
    ("gpt-oss-20b", 0.07, 0.30),
    ("gpt-oss-safeguard-120b", 0.15, 0.60),
    ("gpt-oss-safeguard-20b", 0.07, 0.20),
]:
    OPENAI_MODELS[_model_id] = ModelPrice(
        _model_id,
        _model_id,
        _input,
        _output,
        cache_read_mult=0,
        geo_supported=False,
        tool_prompt_auto=0,
        tool_prompt_any=0,
        new_tokenizer=False,
        keeps_prior_thinking=False,
        provider="openai",
        notes=("Bedrock only; no prompt-cache price is published",),
    )
MODELS.update(OPENAI_MODELS)

BEDROCK_REGIONS = frozenset({"us-east-1", "us-east-2", "us-west-2"})
BEDROCK_ENDPOINTS = ("global", "us", "regional")
_IAD = frozenset({"us-east-1"})
_OREGON = frozenset({"us-west-2"})
_EAST = frozenset({"us-east-1", "us-east-2"})

# Each row is (input, output, 5m write, 1h write, read). Global and geographic
# routes have independently published rows. A model available on AWS can still
# lack an audited price for a particular route; that route is rejected.
_BEDROCK_CLAUDE_GLOBAL = {
    "claude-fable-5-2": (8.0, 40.0, 10.0, 16.0, 0.2),
    "claude-mythos-5-2": (8.0, 40.0, 10.0, 16.0, 0.2),
    "claude-haiku-5-5": (0.1, 0.5, 0.125, 0.2, 0.01),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 4.0, 0.1),
    "claude-opus-5-5": (4.0, 20.0, 5.0, 8.0, 0.2),
    "claude-sonnet-4-6": (3.0, 15.0, 3.75, 6.0, 0.3),
    "claude-opus-4-6": (5.0, 25.0, 6.25, 10.0, 0.5),
    "claude-opus-4-5": (5.0, 25.0, 6.25, 10.0, 0.5),
    "claude-haiku-4-5": (1.0, 5.0, 1.25, 2.0, 0.1),
    "claude-sonnet-4-5": (3.0, 15.0, 3.75, 6.0, 0.3),
    "claude-sonnet-4-0": (3.0, 15.0, 3.75, None, 0.3),
}
_BEDROCK_CLAUDE_GEO = {
    "claude-fable-5-2": (8.8, 44.0, 11.0, 17.6, 0.22),
    "claude-mythos-5-2": (8.8, 44.0, 11.0, 17.6, 0.22),
    "claude-haiku-5-5": (0.11, 0.55, 0.1375, 0.22, 0.011),
    "claude-sonnet-5-5": (2.2, 11.0, 2.75, 4.4, 0.11),
    "claude-opus-5-5": (4.4, 22.0, 5.5, 8.8, 0.22),
    "claude-fable-5-1": (11.0, 55.0, 13.75, 22.0, 0.275),
    "claude-mythos-5-1": (11.0, 55.0, 13.75, 22.0, 0.275),
    "claude-opus-5": (5.5, 27.5, 6.875, 11.0, 0.55),
    "claude-sonnet-5": (2.2, 11.0, 2.75, 4.4, 0.22),
    "claude-fable-5": (11.0, 55.0, 13.75, 22.0, 1.1),
    "claude-mythos-5": (11.0, 55.0, 13.75, 22.0, 1.1),
    "claude-opus-4-8": (5.5, 27.5, 6.875, 11.0, 0.55),
    "claude-opus-4-7": (5.5, 27.5, 6.875, 11.0, 0.55),
    "claude-sonnet-4-6": (3.3, 16.5, 4.125, 6.6, 0.33),
    "claude-opus-4-6": (5.5, 27.5, 6.875, 11.0, 0.55),
    "claude-sonnet-4-5": (3.3, 16.5, 4.125, 6.6, 0.33),
    "claude-haiku-4-5": (1.1, 5.5, 1.375, 2.2, 0.11),
    "claude-opus-4-5": (5.5, 27.5, 6.875, 11.0, 0.55),
    "claude-opus-4-1": (15.0, 75.0, 18.75, None, 1.5),
    "claude-sonnet-4-0": (3.0, 15.0, 3.75, None, 0.3),
    "claude-3-5-haiku": (0.8, 4.0, 1.0, None, 0.08),
}

BEDROCK_AVAILABILITY: dict[str, dict[str, frozenset[str]]] = {
    key: {"global": BEDROCK_REGIONS} for key in _BEDROCK_CLAUDE_GLOBAL
}
for _key in _BEDROCK_CLAUDE_GEO:
    if _key not in {"claude-sonnet-5-5", "claude-mythos-5"}:
        BEDROCK_AVAILABILITY.setdefault(_key, {})["us"] = BEDROCK_REGIONS
for _key in (
    "claude-fable-5-2",
    "claude-mythos-5-2",
    "claude-haiku-5-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
):
    BEDROCK_AVAILABILITY.setdefault(_key, {})["regional"] = _IAD
BEDROCK_AVAILABILITY["claude-haiku-4-5"]["regional"] = BEDROCK_REGIONS
BEDROCK_AVAILABILITY["claude-3-5-haiku"]["regional"] = _OREGON

# Closed OpenAI cards publish a 10% premium for US geographic/Mantle routes;
# global prices match their OpenAI Standard tier. These models have no Batch
# tier on Bedrock. GPT-6.1 Sol's global base rate is only a pricing reference.
_BEDROCK_OPENAI = frozenset(
    {
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.4",
    }
)
for _key in _BEDROCK_OPENAI:
    BEDROCK_AVAILABILITY[_key] = {}
    if _key not in {"gpt-5.5", "gpt-5.4"}:
        BEDROCK_AVAILABILITY[_key]["us"] = BEDROCK_REGIONS
    if _key not in {"gpt-6.1-sol", "gpt-5.5", "gpt-5.4"}:
        BEDROCK_AVAILABILITY[_key]["global"] = BEDROCK_REGIONS
    BEDROCK_AVAILABILITY[_key]["regional"] = (
        _IAD
        if _key in {"gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna"}
        else _IAD | _OREGON
        if _key == "gpt-6-astra"
        else _EAST
        if _key in {"gpt-5.6-sol", "gpt-5.5"}
        else BEDROCK_REGIONS
    )
_BEDROCK_OSS = {
    "gpt-oss-120b": (0.15, 0.6),
    "gpt-oss-20b": (0.07, 0.3),
    "gpt-oss-safeguard-120b": (0.15, 0.6),
    "gpt-oss-safeguard-20b": (0.07, 0.2),
}
for _key in _BEDROCK_OSS:
    BEDROCK_AVAILABILITY[_key] = {"regional": BEDROCK_REGIONS}

_BEDROCK_CLAUDE_BATCH = frozenset(
    {
        "claude-opus-5",
        "claude-sonnet-4-6",
        "claude-opus-4-6",
        "claude-opus-4-5",
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-0",
        "claude-3-5-haiku",
    }
)
_BEDROCK_UNPRICED_LONG = frozenset(
    {
        "claude-sonnet-4-0",
        "claude-sonnet-4-5",
        "claude-sonnet-4-6",
        "claude-opus-4-6",
    }
)
# Long-context rows published by AWS, applied whole-request past the threshold
# (assumption; the price file does not state the billing rule). Global rates;
# other routes are 1.1x.
_BEDROCK_LONG_CONTEXT = {"claude-haiku-5-5": (0.5, 2.5, 0.625, 1.0, 0.05)}
_BEDROCK_LONG_CONTEXT_THRESHOLD = 100_000
_OPENAI_LONG_CONTEXT_THRESHOLD = 272_000


def long_context_cutoff(model: ModelPrice, platform: str) -> tuple[int, bool] | None:
    """Return the priced cutoff and whether the long tier includes that count."""
    key = model.model_id
    if platform == "vertex" and key in VERTEX_LONG_CONTEXT:
        return VERTEX_LONG_CONTEXT_THRESHOLDS.get(key, VERTEX_LONG_CONTEXT_THRESHOLD), True
    if platform == "bedrock" and key in _BEDROCK_LONG_CONTEXT:
        return _BEDROCK_LONG_CONTEXT_THRESHOLD, False
    if (
        (platform == "openai" and key in _OPENAI_STANDARD_LONG)
        or (platform == "bedrock" and key in _BEDROCK_OPENAI)
    ):
        return _OPENAI_LONG_CONTEXT_THRESHOLD, False
    if platform == model.provider and model.long_context_threshold is not None:
        return model.long_context_threshold, platform == "xai"
    return None


def uses_long_context(model: ModelPrice, platform: str, total_input: int) -> bool:
    cutoff = long_context_cutoff(model, platform)
    if cutoff is None:
        return False
    threshold, inclusive = cutoff
    return total_input >= threshold if inclusive else total_input > threshold


def _scaled_rates(rates: ProviderRates, multiplier: float) -> ProviderRates:
    def scale(value: float | None) -> float | None:
        return None if value is None else value * multiplier

    return ProviderRates(
        rates.input * multiplier,
        rates.output * multiplier,
        scale(rates.cache_read),
        scale(rates.cache_write),
        scale(rates.write_5m),
        scale(rates.write_1h),
    )


def provider_rates(
    model: ModelPrice,
    platform: str,
    endpoint: str = "global",
    region: str = "us-east-1",
    batch: bool = False,
    fast: bool = False,
    total_input: int = 0,
) -> ProviderRates:
    """Resolve token rates for a price book and reject unsupported options."""
    key = model.model_id
    if batch and fast:
        raise ValueError("batch and fast pricing cannot be combined")
    if total_input < 0:
        raise ValueError("total_input must be nonnegative")
    if platform in DIRECT_TOKEN_PLATFORMS:
        if endpoint not in {"global", ""}:
            raise ValueError(f"regional processing rates are not modeled for {platform}")
        if key != _DIRECT_MODELS[platform].model_id:
            raise ValueError(f"{model.name} is not on the {platform} price list")
        if fast or (batch and platform == "subq"):
            tier = "fast" if fast else "batch"
            raise ValueError(f"{model.name} has no {tier} price in this book")
        input_rate, output_rate = model.input, model.output
        if (
            uses_long_context(model, platform, total_input)
            and model.long_input is not None
            and model.long_output is not None
        ):
            input_rate, output_rate = model.long_input, model.long_output
        rates = ProviderRates(input_rate, output_rate, input_rate * model.cache_read_mult, None)
        if batch and platform == "gemini":
            return ProviderRates(
                input_rate * BATCH_MULT, output_rate * BATCH_MULT, rates.cache_read, None
            )
        return _scaled_rates(rates, 0.8) if batch else rates
    if platform == "openai":
        if endpoint not in {"global", ""}:
            raise ValueError("OpenAI regional processing rates are not in this price book")
        if model.provider != "openai" or key not in _OPENAI_STANDARD:
            raise ValueError(f"{model.name} is not on the OpenAI API price list")
        table = _OPENAI_BATCH if batch else _OPENAI_FAST if fast else _OPENAI_STANDARD
        if key not in table:
            raise ValueError(f"{model.name} has no published {'batch' if batch else 'fast'} rate")
        if uses_long_context(model, platform, total_input):
            long_table = (
                _OPENAI_BATCH_LONG
                if batch
                else _OPENAI_FAST_LONG
                if fast
                else _OPENAI_STANDARD_LONG
            )
            if key not in long_table:
                raise ValueError(
                    f"{model.name} has no published long-context "
                    f"{'batch' if batch else 'fast'} rate"
                )
            return long_table[key]
        return table[key]
    if platform != "bedrock":
        raise ValueError(f"no explicit token rate table for {platform}")
    if endpoint not in BEDROCK_ENDPOINTS:
        raise ValueError(f"Bedrock endpoint must be one of {', '.join(BEDROCK_ENDPOINTS)}")
    if region not in BEDROCK_REGIONS:
        raise ValueError(
            f"Bedrock region {region!r} is not audited; "
            f"supported: {', '.join(sorted(BEDROCK_REGIONS))}"
        )
    if region not in BEDROCK_AVAILABILITY.get(key, {}).get(endpoint, frozenset()):
        raise ValueError(
            f"{model.name} has no audited Bedrock {endpoint} price/availability in {region}"
        )
    if key in _BEDROCK_OSS:
        input_rate, output_rate = _BEDROCK_OSS[key]
        # Published Standard/Priority/Batch cells use 1.75x / 0.5x.
        multiplier = 0.5 if batch else 1.75 if fast else 1.0
        return ProviderRates(input_rate * multiplier, output_rate * multiplier, None, None)
    if fast:
        raise ValueError(f"{model.name} has no Bedrock Fast/Priority tier in this price book")
    if key in _BEDROCK_OPENAI:
        if batch:
            raise ValueError(f"{model.name} does not support Bedrock batch inference")
        rates = (
            _OPENAI_STANDARD_LONG[key]
            if uses_long_context(model, platform, total_input)
            else _OPENAI_STANDARD[key]
        )
        return _scaled_rates(rates, 1.0 if endpoint == "global" else 1.1)
    if total_input > 200_000 and key in _BEDROCK_UNPRICED_LONG:
        raise ValueError(
            f"{model.name} Bedrock long-context rates above 200K "
            "are not available in the audited price data"
        )
    raw = (_BEDROCK_CLAUDE_GLOBAL if endpoint == "global" else _BEDROCK_CLAUDE_GEO)[key]
    input_rate, output_rate, write_5m, write_1h, read = raw
    long = _BEDROCK_LONG_CONTEXT.get(key)
    if long and uses_long_context(model, platform, total_input):
        route_mult = 1.0 if endpoint == "global" else 1.1
        input_rate, output_rate, write_5m, write_1h, read = (
            value * route_mult for value in long
        )
    if batch:
        if key not in _BEDROCK_CLAUDE_BATCH or endpoint == "regional":
            # The legacy Haiku single-region batch API is available in Oregon.
            if not (key == "claude-3-5-haiku" and endpoint == "regional" and region == "us-west-2"):
                raise ValueError(f"{model.name} has no Bedrock {endpoint} batch rate/availability")
        if key == "claude-3-5-haiku" and endpoint == "us" and region != "us-east-1":
            raise ValueError("Claude Haiku 3.5 Bedrock US batch is only audited from us-east-1")
        return ProviderRates(input_rate * 0.5, output_rate * 0.5, None, None)
    return ProviderRates(input_rate, output_rate, read, None, write_5m, write_1h)


def cache_policy(model: ModelPrice, platform: str) -> CachePolicy:
    if platform in DIRECT_TOKEN_PLATFORMS:
        return CachePolicy(0, (), "5m", simulated=False)
    if model.provider == "openai":
        modern = (
            model.model_id in _OPENAI_STANDARD
            and _OPENAI_STANDARD[model.model_id].cache_write is not None
        )
        if platform == "bedrock" and model.model_id in {"gpt-6-astra", "gpt-6.1-sol"}:
            # 6.1 has no explicit cache support; Astra only lists it on Mantle.
            # Endpoint-independent simulation is deliberately conservative.
            modern = False
        if model.model_id in _BEDROCK_OSS:
            return CachePolicy(model.min_cacheable, (), "30m", simulated=False)
        return CachePolicy(1024, ("30m",), "30m", simulated=modern)
    if platform == "bedrock":
        minimum = 4096 if model.model_id == "claude-opus-4-7" else model.min_cacheable
        raw = _BEDROCK_CLAUDE_GEO.get(model.model_id)
        if raw is None:
            return CachePolicy(minimum, (), "5m", simulated=False)
        ttls = ("5m", "1h") if raw[3] is not None else ("5m",)
        return CachePolicy(minimum, ttls, "5m")
    return CachePolicy(model.min_cacheable, ("5m", "1h"), "5m")


def pricing_source(platform: str) -> str:
    return {
        "anthropic": PRICING_SOURCE,
        "vertex": VERTEX_PRICING_SOURCE,
        "openai": OPENAI_PRICING_SOURCE,
        "bedrock": BEDROCK_PRICING_SOURCE,
        **_DIRECT_PRICING_SOURCES,
    }[platform]


def pricing_as_of(platform: str) -> str:
    """Snapshot date of the price book used for ``platform``."""
    if platform in DIRECT_TOKEN_PLATFORMS:
        return "2026-12-10"
    return {
        "anthropic": PRICING_AS_OF,
        "vertex": VERTEX_PRICING_AS_OF,
        "openai": OPENAI_PRICING_AS_OF,
        "bedrock": BEDROCK_PRICING_AS_OF,
    }[platform]


def platform_models(
    platform: str, endpoint: str = "global", region: str = "us-east-1"
) -> list[ModelPrice]:
    if platform in DIRECT_TOKEN_PLATFORMS:
        model = _DIRECT_MODELS[platform]
        provider_rates(model, platform, endpoint, region)
        return [model]
    if platform == "anthropic":
        return [model for model in MODELS.values() if model.provider == "anthropic"]
    if platform == "vertex":
        if endpoint not in VERTEX_ENDPOINT_MULT:
            raise ValueError(f"unknown Vertex endpoint {endpoint!r}")
        return [MODELS[key] for key in VERTEX_AVAILABILITY if endpoint in VERTEX_AVAILABILITY[key]]
    if platform == "openai":
        if endpoint not in {"global", ""}:
            raise ValueError("OpenAI regional processing rates are not in this price book")
        return [MODELS[key] for key in _OPENAI_STANDARD]
    if platform == "bedrock":
        if endpoint not in BEDROCK_ENDPOINTS or region not in BEDROCK_REGIONS:
            raise ValueError("unsupported Bedrock endpoint or unaudited region")
        return [
            MODELS[key]
            for key, routes in BEDROCK_AVAILABILITY.items()
            if region in routes.get(endpoint, ())
        ]
    raise ValueError(f"unknown platform {platform!r}")


def default_model(platform: str) -> str:
    if platform in DIRECT_TOKEN_PLATFORMS:
        return _DIRECT_MODELS[platform].model_id
    return (
        "gpt-6.1-sol"
        if platform == "openai"
        else "claude-sonnet-5-5"
        if platform == "bedrock"
        else "claude-opus-5"
    )


def model_endpoint(model_id: str) -> str | None:
    """Preserve a Bedrock route before normalizing its model ID.

    Bare provider-prefixed IDs name in-Region models; cross-Region profiles
    carry an explicit route prefix. Unsupported routes must still survive
    normalization so validation cannot silently use a different price book.
    """
    match = re.match(
        r"^(global|us|eu|apac|au|jp|in|us-gov)\.(?:anthropic|openai)\.",
        model_id.strip().lower(),
    )
    if match:
        return match[1]
    if model_id.strip().lower().startswith(("anthropic.", "openai.")):
        return "regional"
    return None


def platform_problems(
    model: ModelPrice,
    platform: str,
    endpoint: str,
    batch: bool = False,
    web_searches: int = 0,
    region: str = "us-east-1",
) -> tuple[list[str], list[str]]:
    """(errors, warnings) for pricing ``model`` on a platform/endpoint."""
    errors: list[str] = []
    warnings: list[str] = []
    if platform not in PLATFORMS:
        errors.append(f"platform must be one of {', '.join(PLATFORMS)} (got {platform!r})")
    elif platform in ("openai", "bedrock", *DIRECT_TOKEN_PLATFORMS):
        try:
            provider_rates(model, platform, endpoint, region, batch=batch)
        except ValueError as exc:
            errors.append(str(exc))
        if platform == "bedrock" and web_searches:
            errors.append("Bedrock built-in web search pricing is not in this price book")
        if platform in DIRECT_TOKEN_PLATFORMS and web_searches:
            errors.append(f"{platform} web-search tool fees are outside token pricing")
        if platform == "bedrock" and model.model_id.startswith("claude-mythos"):
            warnings.append(
                "Bedrock Mythos access is gated; model access must be approved separately"
            )
    elif platform == "vertex":
        if endpoint not in VERTEX_ENDPOINT_MULT:
            errors.append(
                f"vertex endpoint must be one of {', '.join(VERTEX_ENDPOINT_MULT)} "
                f"(got {endpoint!r})"
            )
        elif model.model_id not in VERTEX_AVAILABILITY:
            errors.append(f"{model.name} is not on the Vertex AI price list")
        elif endpoint not in VERTEX_AVAILABILITY[model.model_id]:
            warnings.append(
                f"{model.name} is not listed for the Vertex '{endpoint}' endpoint "
                f"(listed: {', '.join(sorted(VERTEX_AVAILABILITY[model.model_id]))}); "
                "priced at the endpoint's +10% anyway"
            )
        if web_searches and model.model_id not in VERTEX_WEB_SEARCH_MODELS:
            warnings.append(
                f"Vertex's web search price lists no support for {model.name}; "
                "searches are priced at $10/1k anyway"
            )
        if batch and (model.model_id, endpoint) in VERTEX_BATCH_OVERRIDES:
            warnings.append(
                f"Vertex lists {model.name} {endpoint} batch input/output at "
                f"${VERTEX_BATCH_OVERRIDES[(model.model_id, endpoint)][0]:g}/"
                f"${VERTEX_BATCH_OVERRIDES[(model.model_id, endpoint)][1]:g}, out of line with "
                "its other batch rows; batch rows use the published figure"
            )
    elif model.provider != "anthropic":
        errors.append(f"{model.name} is not on the Claude API price list")
    elif endpoint not in ("global", ""):
        errors.append("Claude API endpoints use --geo us for regional pricing")
    return errors, warnings


_ALIASES = {
    "claude-opus-4": "claude-opus-4-0",
    "claude-sonnet-4": "claude-sonnet-4-0",
    "claude-haiku-3-5": "claude-3-5-haiku",
    "grok-4.7-latest": "grok-4.7",
}


def resolve_model(model: str) -> ModelPrice:
    """Map any spelling seen in the wild to a price entry.

    Accepts bare IDs, dated snapshots (``claude-sonnet-4-5-20250929``),
    Vertex ``@`` versions, Bedrock ``anthropic.``/region prefixes and ``-v1:0``
    suffixes, and Claude Code's ``[1m]`` suffix.
    """
    key = model.strip().lower()
    if key.startswith("models/gemini-"):
        key = key.removeprefix("models/")
    key = re.sub(r"\[.*?\]$", "", key)
    key = key.split("@", 1)[0]
    key = re.sub(r"^(?:(?:global|us|eu|apac|au|jp|in|us-gov)\.)?(?:anthropic|openai)\.", "", key)
    # Some snapshots have distinct prices, e.g. gpt-4o-2024-05-13. Resolve
    # those before treating other dates as spelling variants of the base model.
    if key in MODELS:
        return MODELS[key]
    key = re.sub(r"-1:\d+$", "", key)  # Bedrock gpt-oss-120b-1:0
    key = re.sub(r"-v\d+(?::\d+)?$", "", key)
    key = re.sub(r"-\d{8}$", "", key)
    key = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", key)
    key = _ALIASES.get(key, key)
    if key in MODELS:
        return MODELS[key]
    raise KeyError(f"unknown model {model!r}; known: {', '.join(MODELS)}")
