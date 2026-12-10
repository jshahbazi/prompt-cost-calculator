"""Normalize recorded provider usage into disjoint token billing categories.

OpenAI totals include cache reads and writes. Anthropic and Bedrock Converse
input counters exclude them. Reasoning tokens are already part of output.
The result prices token usage at the selected public rates; hosted tools,
audio-specific rates, provisioned capacity, and account discounts are outside
its scope.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .pricing import (
    ANTHROPIC_BILLED_REFUSAL_CATEGORIES,
    ModelPrice,
    cache_policy,
    model_endpoint,
    platform_problems,
    pricing_as_of,
    pricing_source,
    provider_rates,
    resolve_model,
)
from .sim import Settings, price_usage

_SCHEMA_SOURCES = {
    "openai_responses": "https://developers.openai.com/api/docs/guides/prompt-caching",
    "openai_chat_completions": (
        "https://developers.openai.com/api/reference/resources/chat/subresources/completions"
    ),
    "anthropic_messages": "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
    "bedrock_converse": "https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html",
    "gemini_generate_content": "https://ai.google.dev/api/generate-content",
    "xai_chat_completions": "https://docs.grok.com/developers/model-capabilities/text/best-practices",
    "xai_responses": "https://docs.grok.com/developers/model-capabilities/text/best-practices",
    "subq_chat_completions": "https://docs.subq.ai/using-the-api/models/",
    "subq_responses": "https://docs.subq.ai/endpoints/responses-api/",
}


@dataclass
class _Usage:
    schema: str
    uncached: int
    output: int
    read: int = 0
    write: int = 0
    write_5m: int = 0
    write_1h: int = 0
    reasoning: int = 0
    warnings: list[str] = field(default_factory=list)
    estimated: bool = False

    @property
    def tokens(self) -> dict[str, int]:
        writes = self.write + self.write_5m + self.write_1h
        return {
            "input": self.uncached + self.read + writes,
            "uncached": self.uncached,
            "cache_read": self.read,
            "cache_write": writes,
            "cache_write_5m": self.write_5m,
            "cache_write_1h": self.write_1h,
            "output": self.output,
            "reasoning": self.reasoning,
        }

    def assumption(self, warning: str) -> None:
        self.warnings.append(warning)
        self.estimated = True


def _object(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    return value


def _count(data: dict[str, Any], key: str, *, required: bool = False) -> int:
    if key not in data or (not required and data[key] is None):
        if required:
            raise ValueError(f"usage is missing {key}")
        return 0
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer (got {value!r})")
    return value


def _same_counts(*values: tuple[dict[str, Any], str]) -> int:
    """Accept aliases without summing duplicate descriptions of one counter."""
    counts = [_count(data, key) for data, key in values if data.get(key) is not None]
    if counts and any(count != counts[0] for count in counts):
        names = ", ".join(key for data, key in values if key in data)
        raise ValueError(f"conflicting usage counters: {names}")
    return counts[0] if counts else 0


def _details(data: dict[str, Any], key: str) -> dict[str, Any]:
    return _object(data[key], key) if data.get(key) is not None else {}


def _reject_audio(*details: dict[str, Any]) -> None:
    for data in details:
        if _count(data, "audio_tokens"):
            raise ValueError("audio token pricing is not supported by recorded text usage")


def _openai_usage(
    data: dict[str, Any],
    *,
    premium_write: bool,
    cached_input_supported: bool,
    schema_prefix: str = "openai",
    allow_cache_writes: bool = True,
) -> _Usage:
    if "cache_creation_input_tokens" in data or "cache_creation" in data:
        raise ValueError("Anthropic cache-creation fields cannot be used with an OpenAI model")
    chat = "prompt_tokens" in data or "completion_tokens" in data
    in_key, out_key = (
        ("prompt_tokens", "completion_tokens") if chat else ("input_tokens", "output_tokens")
    )
    in_details = _details(data, "prompt_tokens_details" if chat else "input_tokens_details")
    out_details = _details(data, "completion_tokens_details" if chat else "output_tokens_details")
    _reject_audio(in_details, out_details)
    input_tokens = _count(data, in_key, required=True)
    output_tokens = _count(data, out_key, required=True)
    read = _same_counts(
        (in_details, "cached_tokens"), (data, "cached_tokens"), (data, "cache_read_input_tokens")
    )
    write = _same_counts((in_details, "cache_write_tokens"), (data, "cache_write_tokens"))
    if not allow_cache_writes and write:
        raise ValueError("cache-write usage is not supported for this provider")
    reasoning = _same_counts((out_details, "reasoning_tokens"), (data, "reasoning_tokens"))
    if read + write > input_tokens:
        raise ValueError("cached_tokens + cache_write_tokens exceeds total input tokens")
    # xAI Chat Completions reports completion_tokens without reasoning tokens;
    # its Responses API output_tokens already includes reasoning.
    separate_reasoning = schema_prefix == "xai" and chat
    if reasoning > output_tokens and not separate_reasoning:
        raise ValueError("reasoning_tokens exceeds total output tokens")
    billable_output = output_tokens + reasoning if separate_reasoning else output_tokens
    if "total_tokens" in data and _count(data, "total_tokens") != input_tokens + billable_output:
        raise ValueError("total_tokens does not equal input plus output tokens")
    result = _Usage(
        f"{schema_prefix}_{'chat_completions' if chat else 'responses'}",
        input_tokens - read - write,
        billable_output,
        read=read,
        write=write,
        reasoning=reasoning,
    )
    read_present = any(
        container.get(key) is not None
        for container, key in (
            (in_details, "cached_tokens"),
            (data, "cached_tokens"),
            (data, "cache_read_input_tokens"),
        )
    )
    write_present = any(
        container.get("cache_write_tokens") is not None for container in (in_details, data)
    )
    if cached_input_supported and input_tokens and not read_present:
        result.assumption("cache-read counter missing; assuming zero cached input tokens")
    # GPT-5.6 and later have a distinct write rate; absent counters cannot be
    # recovered from a total or inferred safely from the cache minimum.
    if premium_write and input_tokens > read and not write_present:
        result.assumption(
            "cache-write counter missing; all input not read from cache is priced at the "
            "standard input rate, which may understate cache-write charges"
        )
    return result


def _gemini_usage(data: dict[str, Any]) -> _Usage:
    """Gemini Developer API usageMetadata uses inclusive prompt/output totals."""
    if any(
        key in data
        for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")
    ):
        raise ValueError("Gemini usageMetadata fields cannot be mixed with OpenAI token counters")
    prompt = _count(data, "promptTokenCount", required=True)
    output = _count(data, "candidatesTokenCount")
    read = _count(data, "cachedContentTokenCount")
    reasoning = _count(data, "thoughtsTokenCount")
    if read > prompt:
        raise ValueError("cachedContentTokenCount exceeds promptTokenCount")
    if _count(data, "toolUsePromptTokenCount"):
        raise ValueError(
            "toolUsePromptTokenCount is not supported by token-only pricing; "
            "recorded usage may include separately priced tool activity"
        )
    for key in ("promptTokensDetails", "candidatesTokensDetails", "toolUsePromptTokensDetails"):
        entries = data.get(key)
        if entries is not None:
            if not isinstance(entries, list):
                raise ValueError(f"{key} must be an array")
            for entry in entries:
                detail = _object(entry, key + " entry")
                modality = detail.get("modality")
                if modality not in (None, "TEXT", "IMAGE", "VIDEO") and _count(
                    detail, "tokenCount"
                ):
                    raise ValueError(f"{key} includes unsupported {modality!r} token usage")
    # Gemini reports thought tokens separately from candidate tokens; both
    # are billed as output. Avoid relying on totalTokenCount to add them twice.
    output += reasoning
    if "totalTokenCount" in data and _count(data, "totalTokenCount") != prompt + output:
        raise ValueError("totalTokenCount does not equal prompt plus candidate tokens")
    if any(
        key in data
        for key in ("cacheWriteTokens", "cache_write_tokens", "cache_creation_input_tokens")
    ):
        raise ValueError("Gemini cache storage/write usage is not represented by usageMetadata")
    result = _Usage(
        "gemini_generate_content", prompt - read, output, read=read, reasoning=reasoning
    )
    if prompt and "cachedContentTokenCount" not in data:
        result.assumption("cachedContentTokenCount missing; assuming zero cached input tokens")
    return result


def _assign_claude_writes(
    result: _Usage, total: int, split: dict[str, int] | None, ttl: str | None
) -> None:
    if split is not None:
        if sum(split.values()) != total:
            raise ValueError("cache-write TTL breakdown does not equal cache-write tokens")
        result.write_5m = split.get("5m", 0)
        result.write_1h = split.get("1h", 0)
    elif total:
        if ttl == "1h":
            result.write_1h = total
        else:
            result.write_5m = total
        if ttl is None:
            result.assumption("cache-write TTL missing; assuming the 5-minute write rate")


def _claude_usage(data: dict[str, Any], ttl: str | None, *, converse: bool) -> _Usage:
    if ttl not in (None, "5m", "1h"):
        raise ValueError("Claude cache-write TTL must be 5m or 1h")
    if converse:
        input_tokens = _count(data, "inputTokens", required=True)
        output_tokens = _count(data, "outputTokens", required=True)
        read = _same_counts(
            (data, "cacheReadInputTokens"),
            (data, "cacheReadInputTokenCount"),
            (data, "cache_read_input_tokens"),
        )
        total_write = _same_counts(
            (data, "cacheWriteInputTokens"),
            (data, "cacheWriteInputTokenCount"),
            (data, "cache_write_tokens"),
        )
        split: dict[str, int] | None = None
        if "cacheDetails" in data:
            details = data["cacheDetails"]
            if not isinstance(details, list):
                raise ValueError("cacheDetails must be an array")
            split = {"5m": 0, "1h": 0}
            for entry in details:
                detail = _object(entry, "cacheDetails entry")
                duration = detail.get("ttl")
                if duration not in split:
                    raise ValueError("cacheDetails TTL must be 5m or 1h")
                split[duration] += _count(detail, "inputTokens", required=True)
            if not any(
                data.get(key) is not None
                for key in (
                    "cacheWriteInputTokens",
                    "cacheWriteInputTokenCount",
                    "cache_write_tokens",
                )
            ):
                total_write = sum(split.values())
        if "totalTokens" in data:
            _count(data, "totalTokens")
        schema = "bedrock_converse"
    else:
        input_tokens = _count(data, "input_tokens", required=True)
        output_tokens = _count(data, "output_tokens", required=True)
        read = _count(data, "cache_read_input_tokens")
        total_write = _same_counts(
            (data, "cache_creation_input_tokens"), (data, "cache_write_tokens")
        )
        split = None
        if "cache_creation" in data:
            details = _details(data, "cache_creation")
            if "ephemeral_5m_input_tokens" in details or "ephemeral_1h_input_tokens" in details:
                split = {
                    "5m": _count(details, "ephemeral_5m_input_tokens"),
                    "1h": _count(details, "ephemeral_1h_input_tokens"),
                }
                if not any(
                    data.get(key) is not None
                    for key in ("cache_creation_input_tokens", "cache_write_tokens")
                ):
                    total_write = sum(split.values())
        schema = "anthropic_messages"
    result = _Usage(schema, input_tokens, output_tokens, read=read)
    _assign_claude_writes(result, total_write, split, ttl)
    return result


def _record_usage(
    record: dict[str, Any],
    model: ModelPrice,
    ttl: str | None,
    *,
    premium_write: bool,
    cached_input_supported: bool,
) -> _Usage:
    data = _object(record["usage"], "usage") if "usage" in record else record
    signatures = sum(
        any(key in data for key in keys)
        for keys in (
            ("inputTokens", "outputTokens"),
            ("prompt_tokens", "completion_tokens"),
            ("input_tokens", "output_tokens"),
        )
    )
    if signatures > 1:
        raise ValueError("usage mixes incompatible token counter schemas")
    if "inputTokens" in data or "outputTokens" in data:
        if model.provider == "anthropic":
            return _claude_usage(data, ttl, converse=True)
        if ttl not in (None, "30m"):
            raise ValueError("OpenAI Converse cache-write TTL must be 30m")
        input_tokens = _count(data, "inputTokens", required=True)
        output_tokens = _count(data, "outputTokens", required=True)
        read = _same_counts(
            (data, "cacheReadInputTokens"),
            (data, "cacheReadInputTokenCount"),
            (data, "cache_read_input_tokens"),
        )
        write = _same_counts(
            (data, "cacheWriteInputTokens"),
            (data, "cacheWriteInputTokenCount"),
            (data, "cache_write_tokens"),
        )
        if "cacheDetails" in data:
            entries = data["cacheDetails"]
            if not isinstance(entries, list):
                raise ValueError("cacheDetails must be an array")
            split_write = 0
            for entry in entries:
                detail = _object(entry, "cacheDetails entry")
                if detail.get("ttl") != "30m":
                    raise ValueError("OpenAI Converse cache-write TTL must be 30m")
                split_write += _count(detail, "inputTokens", required=True)
            if any(
                data.get(key) is not None
                for key in (
                    "cacheWriteInputTokens",
                    "cacheWriteInputTokenCount",
                    "cache_write_tokens",
                )
            ):
                if split_write != write:
                    raise ValueError("cache-write TTL breakdown does not equal cache-write tokens")
            else:
                write = split_write
        reasoning = _same_counts((data, "reasoningTokens"), (data, "reasoning_tokens"))
        if reasoning > output_tokens:
            raise ValueError("reasoning tokens exceeds total output tokens")
        if "totalTokens" in data:
            _count(data, "totalTokens")
        return _Usage(
            "bedrock_converse",
            input_tokens,
            output_tokens,
            read=read,
            write=write,
            reasoning=reasoning,
        )
    if "usageMetadata" in data:
        if model.provider != "gemini":
            raise ValueError("Gemini usageMetadata requires a Gemini model")
        if ttl is not None:
            raise ValueError("Gemini direct usage does not support cache-write TTL accounting")
        return _gemini_usage(_object(data["usageMetadata"], "usageMetadata"))
    if model.provider == "gemini" and "promptTokenCount" in data:
        if ttl is not None:
            raise ValueError("Gemini direct usage does not support cache-write TTL accounting")
        return _gemini_usage(data)
    if model.provider in {"xai", "subq"}:
        if ttl is not None:
            raise ValueError(f"{model.provider} usage does not support cache-write TTL accounting")
        if any(key in data for key in ("cache_write_tokens", "cache_creation_input_tokens")):
            raise ValueError(f"{model.provider} usage does not support cache-write counters")
        return _openai_usage(
            data,
            premium_write=False,
            cached_input_supported=True,
            schema_prefix=model.provider,
            allow_cache_writes=False,
        )
    if model.provider == "openai":
        if ttl not in (None, "30m", "24h"):
            raise ValueError("OpenAI recorded usage uses provider-managed cache-write TTLs")
        return _openai_usage(
            data, premium_write=premium_write, cached_input_supported=cached_input_supported
        )
    if "input_tokens_details" in data or "output_tokens_details" in data:
        raise ValueError("OpenAI token-details fields cannot be used with an Anthropic model")
    return _claude_usage(data, ttl, converse=False)


def _record_metadata(record: dict[str, Any], key: str, *aliases: str) -> str | None:
    """Read response-level and native usage metadata without hiding conflicts."""
    containers = [record]
    for usage_key in ("usage", "usageMetadata"):
        if usage_key in record:
            containers.append(_object(record[usage_key], usage_key))
    values: list[str] = []
    for container in containers:
        for name in (key, *aliases):
            value = container.get(name)
            if value is None:
                continue
            if key == "service_tier" and isinstance(value, dict):
                value = value.get("type")
            if not isinstance(value, str):
                raise ValueError(f"recorded {key} must be a string")
            values.append(value)
    if values and any(value != values[0] for value in values):
        raise ValueError(f"conflicting recorded {key} metadata")
    return values[0] if values else None


def _validate_record_tier(
    record: dict[str, Any], *, provider: str, platform: str, fast: bool, batch: bool
) -> None:
    tier = _record_metadata(record, "service_tier", "serviceTier")
    speed = _record_metadata(record, "speed")
    native_anthropic = provider == "anthropic" and platform == "anthropic"
    if speed not in (None, "standard", "fast"):
        raise ValueError(f"recorded speed {speed!r} has no supported token price")
    if speed == "fast" and not fast:
        raise ValueError("recorded speed 'fast' requires --fast")
    if speed == "standard" and fast:
        raise ValueError("recorded speed 'standard' conflicts with --fast")
    if speed == "fast" and batch:
        raise ValueError("recorded speed 'fast' conflicts with --batch")
    if tier in {"priority", "fast"} and not native_anthropic:
        if not fast:
            raise ValueError(f"recorded service tier {tier!r} requires --fast")
        if batch or speed == "standard":
            raise ValueError(f"recorded service tier {tier!r} conflicts with selected pricing")
    elif tier == "batch":
        if not batch:
            raise ValueError("recorded batch service tier requires --batch")
        if fast:
            raise ValueError("recorded batch service tier conflicts with --fast")
    elif tier in {"default", "standard"} or (tier == "priority" and native_anthropic):
        # OpenAI selects Batch through its transport, not the response's
        # service_tier enum. A Batch response body can still say "default".
        if batch and platform != "openai":
            raise ValueError(f"recorded service tier {tier!r} conflicts with --batch")
        # Anthropic Priority Tier is a capacity commitment, separate from its
        # premium fast speed. OpenAI Priority uses a distinct token rate.
        if fast and not (native_anthropic and speed == "fast"):
            raise ValueError(f"recorded service tier {tier!r} conflicts with --fast")
    elif tier not in {None, "auto"}:
        raise ValueError(f"recorded service tier {tier!r} has no supported token price")
    config = record.get("performanceConfig")
    if config is not None:
        latency = _object(config, "performanceConfig").get("latency")
        if latency not in (None, "standard"):
            raise ValueError(f"recorded latency mode {latency!r} has no supported token price")


def _refusal_billing(
    usage: dict[str, Any], details: dict[str, Any], *, refused: bool
) -> tuple[bool | None, list[str]]:
    """Separate recorded counters from whether a zero-output refusal is billed."""
    if not refused or _count(usage, "output_tokens", required=True):
        return True, []
    stop = details.get("stop_details")
    if "stop_details" not in details or (isinstance(stop, dict) and "category" not in stop):
        return None, [
            "zero-output refused attempt has no refusal category; its token cost is "
            "excluded and the reported total may understate billed refusal charges"
        ]
    category = _object(stop, "stop_details").get("category") if stop is not None else None
    if category is not None and not isinstance(category, str):
        raise ValueError("refusal category must be a string or null")
    if category in ANTHROPIC_BILLED_REFUSAL_CATEGORIES:
        return True, []
    if category in {None, "cyber", "general_harms"}:
        return False, []
    return None, [
        f"zero-output refusal category {category!r} has no audited billing rule; "
        "its token cost is excluded and the reported total may understate charges"
    ]


def _record_iterations(
    record: dict[str, Any], fallback_model: str | None, platform: str
) -> list[tuple[dict[str, Any], list[str], bool | None, int | None]]:
    """Use Claude's per-iteration records instead of adding top-level duplicates.

    Compaction and advisor sampling also appear here. Top-level counters can
    aggregate tool-loop iterations or cover only the serving fallback model;
    they must never be added to the authoritative iteration counters.
    """
    data = _object(record["usage"], "usage") if "usage" in record else record
    iterations = data.get("iterations")
    if iterations is None or iterations == []:
        billed, notes = _refusal_billing(
            data, record, refused=record.get("stop_reason") == "refusal"
        )
        return [(record, notes, billed, None)]
    if not isinstance(iterations, list):
        raise ValueError("usage.iterations must be an array")
    identifier = record.get(
        "model", record.get("modelId", record.get("modelVersion", fallback_model))
    )
    if not isinstance(identifier, str):
        raise ValueError("model missing; supply --model or a model field in each response")
    try:
        parent = resolve_model(identifier)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    if parent.provider != "anthropic":
        raise ValueError("usage.iterations is only supported for Anthropic usage")
    entries = [_object(entry, "usage.iterations entry") for entry in iterations]
    for entry in entries:
        if entry.get("type", "message") not in {
            "message",
            "fallback_message",
            "compaction",
            "advisor_message",
        }:
            raise ValueError(f"unsupported usage.iterations type {entry.get('type')!r}")
        _count(entry, "input_tokens", required=True)
        _count(entry, "output_tokens", required=True)
        if entry.get("model") is not None and (
            not isinstance(entry["model"], str) or not entry["model"].strip()
        ):
            raise ValueError("usage.iterations model must be a non-empty string")
    main_indices = [
        index
        for index, entry in enumerate(entries)
        if entry.get("type", "message") in {"message", "fallback_message"}
    ]
    terminal = main_indices[-1] if main_indices else len(entries) - 1
    served_model = entries[terminal].get("model") or identifier
    fallback = any(entry.get("type") == "fallback_message" for entry in entries)
    declined_output: dict[str, int] = {}
    if fallback:
        for entry in entries:
            name = entry.get("model") or identifier
            if entry.get("type", "message") == "message" and name != served_model:
                declined_output[name] = declined_output.get(name, 0) + entry["output_tokens"]
    metadata = {
        key: _record_metadata(record, key, *aliases)
        for key, aliases in (
            ("inference_geo", ()),
            ("service_tier", ("serviceTier",)),
            ("speed", ()),
        )
    }
    expanded: list[tuple[dict[str, Any], list[str], bool | None, int | None]] = []
    for index, entry in enumerate(entries):
        name = entry.get("model") or identifier
        outer = {
            key: value
            for key, value in record.items()
            if key
            not in {
                "usage",
                "model",
                "modelId",
                "service_tier",
                "serviceTier",
                "inference_geo",
                "speed",
                "stop_reason",
                "stop_details",
            }
        }
        # Geography and service tier are request-wide. Fallbacks can override
        # speed: the returned attempt's speed cannot establish an earlier
        # model's price. Counters and TTL splits remain per-iteration.
        own = {key: value for key, value in entry.items() if key != "iterations"}
        earlier_model = fallback and name != served_model
        if earlier_model and own.get("speed") is None:
            try:
                attempt_model = resolve_model(name)
            except KeyError as exc:
                raise ValueError(str(exc)) from exc
            if platform == "anthropic" and attempt_model.fast_input is not None:
                raise ValueError(
                    f"iteration {index + 1}: speed missing for earlier fallback model {name}; "
                    "fallback can override speed, so supply per-iteration speed to select "
                    "its token rate"
                )
            own["speed"] = "standard"
        if (
            index == terminal
            and own.get("cache_creation") is None
            and data.get("cache_creation") is not None
            and own.get("cache_creation_input_tokens") == data.get("cache_creation_input_tokens")
        ):
            own["cache_creation"] = data["cache_creation"]
        for key, value in metadata.items():
            if value is not None and own.get(key) is None:
                own[key] = value
        outer.update({"model": name, "usage": own})
        details = entry
        refused = entry.get("stop_reason") == "refusal"
        if index == terminal and record.get("stop_reason") == "refusal":
            refused = True
            if "stop_details" not in entry:
                details = record
        if (
            fallback
            and entry.get("type", "message") == "message"
            and name != served_model
            and not declined_output.get(name)
        ):
            refused = True
        billed, notes = _refusal_billing(own, details, refused=refused)
        expanded.append(
            (outer, [f"iteration {index + 1}: {note}" for note in notes], billed, index + 1)
        )
    return expanded


def price_recorded_usage(
    payload: Any,
    *,
    model: str | None = None,
    platform: str = "anthropic",
    endpoint: str | None = None,
    region: str = "us-east-1",
    batch: bool = False,
    fast: bool = False,
    ttl: str | None = None,
) -> dict[str, Any]:
    """Price a response, bare usage object, or array without dropping records.

    ``model`` supplies identity for records that omit it, as Converse responses
    normally do. An existing response model always retains its identity.
    Invalid counters or unpriced model/platform combinations raise ValueError.
    """
    source_records = payload if isinstance(payload, list) else [payload]
    if not source_records:
        raise ValueError("no usage records supplied")
    records: list[tuple[int, dict[str, Any], list[str], bool | None, int | None]] = []
    for index, value in enumerate(source_records, 1):
        try:
            record = _object(value, "usage record")
            records.extend(
                (index, attempt, notes, billed, iteration)
                for attempt, notes, billed, iteration in _record_iterations(record, model, platform)
            )
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, record, assumptions, billed, iteration in records:
        try:
            identifier = record.get(
                "model", record.get("modelId", record.get("modelVersion", model))
            )
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("model missing; supply --model or a model field in each response")
            route = model_endpoint(identifier)
            identifier_lower = identifier.strip().lower()
            if platform != "bedrock" and (
                route is not None
                or identifier_lower.startswith(("anthropic.", "openai."))
                or identifier_lower.startswith("arn:aws:bedrock:")
            ):
                raise ValueError(
                    "Bedrock model IDs and inference profiles require --platform bedrock"
                )
            if route is not None and endpoint is not None and endpoint != route:
                raise ValueError(
                    f"model inference profile uses endpoint {route!r}, conflicting with "
                    f"--endpoint {endpoint!r}"
                )
            try:
                resolved = resolve_model(identifier)
            except KeyError as exc:
                raise ValueError(str(exc)) from exc
            _validate_record_tier(
                record, provider=resolved.provider, platform=platform, fast=fast, batch=batch
            )
            default_endpoint = (
                "regional"
                if platform == "bedrock" and resolved.model_id.startswith("gpt-oss-")
                else "global"
            )
            effective_endpoint = endpoint or route or default_endpoint
            geo = _record_metadata(record, "inference_geo")
            if geo not in (None, "global", "us"):
                raise ValueError("inference_geo must be global or us")
            geo_us = geo == "us"
            settings = Settings(
                resolved,
                caching="none",
                ttl=cache_policy(resolved, platform).default_ttl,
                platform=platform,
                endpoint=effective_endpoint,
                region=region,
                batch=batch,
                fast=fast,
                geo_us=geo_us,
            )
            errors = settings.validate()
            _, notes = platform_problems(
                resolved, platform, effective_endpoint, batch=batch, region=region
            )
            if errors:
                raise ValueError("; ".join(errors))
            rates = (
                provider_rates(
                    resolved,
                    platform,
                    effective_endpoint,
                    region,
                    batch=batch,
                    fast=fast,
                    total_input=0,
                )
                if platform in {"openai", "bedrock"}
                else None
            )
            premium_write = (
                rates is not None
                and rates.cache_write is not None
                and (rates.cache_write > rates.input)
            )
            usage = _record_usage(
                record,
                resolved,
                ttl,
                premium_write=premium_write,
                cached_input_supported=rates is not None and rates.cache_read is not None,
            )
            if usage.schema == "bedrock_converse" and platform != "bedrock":
                raise ValueError("Bedrock Converse usage requires --platform bedrock")
            if (
                batch
                and platform == "bedrock"
                and (usage.read or usage.write or usage.write_5m or usage.write_1h)
            ):
                raise ValueError("Bedrock batch inference does not support prompt caching")
            for note in [*notes, *assumptions]:
                usage.assumption(note)
            cost = price_usage(
                resolved,
                uncached=usage.uncached,
                write=usage.write,
                write_5m=usage.write_5m,
                write_1h=usage.write_1h,
                read=usage.read,
                output=usage.output,
                platform=platform,
                endpoint=effective_endpoint,
                region=region,
                batch=batch,
                fast=fast,
                geo_us=geo_us,
            )
            if billed is not True:
                cost = {key: 0.0 for key in cost}
            row = {
                "record_index": index,
                "iteration_index": iteration,
                "model": resolved.model_id,
                "original_model": identifier,
                "provider": resolved.provider,
                "platform": platform,
                "endpoint": effective_endpoint,
                "region": region,
                "geo_us": geo_us,
                "schema": usage.schema,
                "source": _SCHEMA_SOURCES[usage.schema],
                "pricing_source": pricing_source(platform),
                "pricing_as_of": pricing_as_of(platform),
                "tokens": usage.tokens,
                "cost": cost,
                "warnings": usage.warnings,
                "complete": not usage.estimated,
                "estimated": usage.estimated,
                "billed": billed,
            }
            rows.append(row)
            warnings.extend(f"record {index}: {warning}" for warning in usage.warnings)
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
    totals = {key: sum(row["tokens"][key] for row in rows) for key in rows[0]["tokens"]}
    costs = {key: sum(row["cost"][key] for row in rows) for key in rows[0]["cost"]}
    estimated = any(row["estimated"] for row in rows)
    endpoints = {row["endpoint"] for row in rows}
    return {
        "source": "recorded_usage",
        "scope": "token_usage_only",
        "status": "estimated" if estimated else "complete",
        "complete": not estimated,
        "estimated": estimated,
        "platform": platform,
        "endpoint": endpoints.pop() if len(endpoints) == 1 else "mixed",
        "region": region,
        "batch": batch,
        "fast": fast,
        "requests": rows,
        "tokens": totals,
        "cost": costs,
        "total": costs["total"],
        "warnings": warnings,
    }


def load_usage(
    path: Path | None,
    *,
    model: str | None = None,
    platform: str = "anthropic",
    endpoint: str | None = None,
    region: str = "us-east-1",
    batch: bool = False,
    fast: bool = False,
    ttl: str | None = None,
    content: str | None = None,
) -> dict[str, Any]:
    """Read JSON or JSONL recorded usage.

    ``content`` supplies the records directly (for a web request); otherwise
    ``path`` is read, with ``None`` reading standard input.
    """
    if content is not None:
        text = content
    else:
        text = path.read_text(encoding="utf-8") if path is not None else sys.stdin.read()
    if not text.strip():
        raise ValueError("no usage records supplied")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        records: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid usage JSON on line {line_number}: {exc.msg}") from exc
        payload = records
    result = price_recorded_usage(
        payload,
        model=model,
        platform=platform,
        endpoint=endpoint,
        region=region,
        batch=batch,
        fast=fast,
        ttl=ttl,
    )
    result["path"] = (
        "request" if content is not None else str(path) if path is not None else "stdin"
    )
    return result
