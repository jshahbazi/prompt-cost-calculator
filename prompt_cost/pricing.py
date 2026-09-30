"""Claude API and Vertex AI price books, transcribed from public pricing pages.

First-party numbers come from PRICING_SOURCE as read on PRICING_AS_OF; Vertex
numbers use VERTEX_PRICING_SOURCE and VERTEX_PRICING_AS_OF. When either page
changes, update its table and date together; nothing else in the tool hardcodes
a price.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PRICING_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICING_AS_OF = "2026-09-30"

CACHE_WRITE_MULT = {"5m": 1.25, "1h": 2.0}
TTL_SECONDS = {"5m": 300.0, "1h": 3600.0}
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
    min_cacheable: int = 1024
    # Claude 4.7+ tokenizer yields ~30% more tokens for the same text.
    new_tokenizer: bool = True
    # Newer models keep prior-turn thinking blocks in context, so thinking
    # tokens are re-billed as input on later turns.
    keeps_prior_thinking: bool = True
    notes: tuple[str, ...] = ()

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
PLATFORMS = ("anthropic", "vertex")
VERTEX_PRICING_SOURCE = (
    "https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing"
    "#anthropics-claude-models"
)
VERTEX_PRICING_AS_OF = "2026-09-30"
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
}
# ">= 200K input tokens: all tokens (input and output) at long context rates."
# (input, output) per MTok at the global endpoint; cache rates scale from input.
VERTEX_LONG_CONTEXT = {"claude-sonnet-4-5": (6.0, 22.5)}
# The column header says "> 200K" but the footnote says "longer than or equal
# to 200K"; the footnote wins. The page prints no long-context batch rates, so
# batch requests over the threshold are assumed to get 50% off the long rates.
VERTEX_LONG_CONTEXT_THRESHOLD = 200_000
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


def platform_problems(
    model: ModelPrice,
    platform: str,
    endpoint: str,
    batch: bool = False,
    web_searches: int = 0,
) -> tuple[list[str], list[str]]:
    """(errors, warnings) for pricing ``model`` on a platform/endpoint."""
    errors: list[str] = []
    warnings: list[str] = []
    if platform not in PLATFORMS:
        errors.append(f"platform must be one of {', '.join(PLATFORMS)} (got {platform!r})")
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
    elif endpoint not in ("global", ""):
        errors.append("--endpoint applies to --platform vertex; first-party uses --geo us")
    return errors, warnings


_ALIASES = {
    "claude-opus-4": "claude-opus-4-0",
    "claude-sonnet-4": "claude-sonnet-4-0",
    "claude-haiku-3-5": "claude-3-5-haiku",
}


def resolve_model(model: str) -> ModelPrice:
    """Map any spelling seen in the wild to a price entry.

    Accepts bare IDs, dated snapshots (``claude-sonnet-4-5-20250929``),
    Vertex ``@`` versions, Bedrock ``anthropic.``/region prefixes and ``-v1:0``
    suffixes, and Claude Code's ``[1m]`` suffix.
    """
    key = model.strip().lower()
    key = re.sub(r"\[.*?\]$", "", key)
    key = key.split("@", 1)[0]
    key = re.sub(r"^(?:[a-z]{2}\.)?anthropic\.", "", key)
    key = re.sub(r"-v\d+(?::\d+)?$", "", key)
    key = re.sub(r"-\d{8}$", "", key)
    key = _ALIASES.get(key, key)
    if key in MODELS:
        return MODELS[key]
    raise KeyError(f"unknown model {model!r}; known: {', '.join(MODELS)}")
