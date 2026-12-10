"""Turn a scenario (YAML/JSON file or CLI flags) into simulator inputs.

A content source is any of:
  "literal text"
  {file: path}              text file (relative to the scenario file)
  {tokens: 1234}            a supplied token count
  {image: "1920x1080"}      model-specific image dimension estimate
  [ ...sources... ]         concatenation

Literal/file identities follow content. Tokens and image dimensions do not
identify content: each occurrence is distinct unless an explicit ``id`` asserts
that the unknown content is the same. Display labels never set cache identity.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .pricing import (
    TEXT_EDITOR_TOOL_TOKENS,
    ModelPrice,
    cache_policy,
    default_model,
    model_endpoint,
    resolve_model,
)
from .sim import Request, Segment, Settings
from .tokens import TokenCounter, image_tokens, text_digest

_DUR = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)")


def parse_duration(value: Any) -> float:
    """Seconds from 90, "90", "1m30s", "2h", "250ms"."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        raise ValueError("duration must be a finite number of seconds or a duration string")
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds):
            raise ValueError("duration must be finite")
        return seconds
    text = str(value).strip().lower()
    try:
        seconds = float(text)
    except ValueError:
        pass
    else:
        if not math.isfinite(seconds):
            raise ValueError("duration must be finite")
        return seconds
    parts = _DUR.findall(text)
    if not parts or "".join(n + u for n, u in parts) != text.replace(" ", ""):
        raise ValueError(f"cannot parse duration {value!r} (use seconds or e.g. 1m30s)")
    scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    seconds = sum(float(n) * scale[u] for n, u in parts)
    if not math.isfinite(seconds):
        raise ValueError("duration must be finite")
    return seconds


def _count(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer (got {value!r})")
    return value


def _flag(data: dict[str, Any], key: str, default: bool = False) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean (got {value!r})")
    return value


def _parse_at(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str) and "T" in value:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return parse_duration(value)


@dataclass
class Loaded:
    settings: Settings
    prefix: list[Segment]
    requests: list[Request]
    counter: TokenCounter


class Builder:
    def __init__(self, model: ModelPrice, counter: TokenCounter, base_dir: Path) -> None:
        self.model = model
        self.counter = counter
        self.base_dir = base_dir
        self._unknown_index = 0

    def _unknown_digest(self, kind: str, value: Any, source: dict[str, Any]) -> str:
        if "id" in source:
            identity = ["explicit", source["id"]]
        else:
            self._unknown_index += 1
            identity = ["occurrence", self._unknown_index]
        return text_digest(json.dumps([kind, value, identity], sort_keys=True))

    def _read(self, path: str) -> str:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.base_dir / p
        return p.read_text(errors="replace")

    def measure(self, source: Any) -> tuple[int, str]:
        """(tokens, content digest) for a content source."""
        if source is None:
            return 0, "none"
        if isinstance(source, list):
            total, digests = 0, []
            for item in source:
                n, d = self.measure(item)
                total += n
                digests.append(d)
            return total, text_digest("|".join(digests))
        if isinstance(source, str):
            return self.counter.count(source, self.model), text_digest(source)
        if isinstance(source, dict):
            if "file" in source:
                text = self._read(source["file"])
                return self.counter.count(text, self.model), text_digest(text)
            if "text" in source:
                return self.counter.count(source["text"], self.model), text_digest(source["text"])
            if "tokens" in source:
                n = _count(source["tokens"], "tokens")
                return n, self._unknown_digest("tokens", n, source)
            if "image" in source:
                if self.counter.provider != "anthropic":
                    raise ValueError(
                        f"{self.model.name} image dimensions are model-specific; "
                        "use {tokens: N} instead"
                    )
                w, h = (int(x) for x in str(source["image"]).lower().split("x"))
                self.counter.note_estimate("image dimensions with model-specific resizing")
                return image_tokens(w, h, self.model), self._unknown_digest("image", [w, h], source)
        raise ValueError(f"unrecognized content source: {source!r}")

    def segment(
        self, label: str, source: Any, breakpoint_after: bool = False, kind: str = "text"
    ) -> Segment:
        n, d = self.measure(source)
        return Segment(label, n, d, breakpoint_after, kind)

    def tools_segment(
        self, tools_source: Any, builtin: list[str], tool_choice: str
    ) -> Segment | None:
        tools: list[Any] = []
        if tools_source is not None:
            if isinstance(tools_source, (str, dict)) and not isinstance(tools_source, list):
                raw = self._read(
                    tools_source["file"] if isinstance(tools_source, dict) else tools_source
                )
                parsed = json.loads(raw)
                tools = parsed.get("tools", parsed) if isinstance(parsed, dict) else parsed
            else:
                tools = list(tools_source)
        if not tools and not builtin:
            return None
        body = json.dumps(tools, sort_keys=True)
        m = self.model
        if self.counter.provider != "anthropic" and builtin:
            raise ValueError(
                f"Claude built-in tools (bash, text_editor) are not supported for {m.name}"
            )
        measured = self.counter.count_tools(tools, m, tool_choice)
        if measured is not None:
            tokens = measured  # definitions + hidden tool-use system prompt, API estimate
        else:
            if self.counter.provider != "anthropic":
                tokens = self.counter.count(body, m) if tools else 0
                return Segment("tools", tokens, text_digest(body + "|" + tool_choice))
            overhead = m.tool_prompt_any if tool_choice in {"any", "tool"} else m.tool_prompt_auto
            if overhead is None:
                overhead = 406 if tool_choice in {"any", "tool"} else 286
                self.counter.note_estimate("fallback tool-use system prompt constant")
            else:
                self.counter.note_estimate("published tool-use system prompt constant")
            tokens = (self.counter.count(body, m) if tools else 0) + overhead
        for name in builtin:
            if name == "bash":
                tokens += m.bash_tool_tokens or 325
                self.counter.note_estimate(
                    "published bash tool constant"
                    if m.bash_tool_tokens is not None
                    else "fallback bash tool constant"
                )
            elif name == "text_editor":
                tokens += TEXT_EDITOR_TOOL_TOKENS
                self.counter.note_estimate("published text editor tool constant")
            else:
                raise ValueError(f"unknown builtin tool {name!r} (bash, text_editor)")
        return Segment("tools", tokens, text_digest(body + "|".join(builtin) + tool_choice))


def load(spec: dict[str, Any], base_dir: Path, overrides: dict[str, Any] | None = None) -> Loaded:
    spec = {**spec, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    requested_model = spec.get("model")
    platform = str(spec.get("platform", ""))
    raw_model = str(requested_model or "")
    route = model_endpoint(raw_model) if raw_model else None
    bedrock_id = route is not None or raw_model.lower().startswith(("anthropic.", "openai."))
    if bedrock_id and platform and platform != "bedrock":
        raise ValueError(f"Bedrock model ID contradicts explicit platform {platform!r}")
    if bedrock_id and not platform:
        platform = "bedrock"
    if route and "endpoint" in spec and spec["endpoint"] != route:
        raise ValueError(
            f"model route {route!r} contradicts explicit endpoint {spec['endpoint']!r}"
        )
    if requested_model is None:
        requested_model = default_model(platform) if platform else "claude-opus-5"
    model = resolve_model(requested_model)
    provider = model.provider
    if not platform:
        platform = provider
    if not spec.get("platform") and model.model_id.startswith("gpt-oss"):
        platform = "bedrock"
    policy = cache_policy(model, platform)
    ttl = str(spec.get("ttl", policy.default_ttl))
    caching = str(spec.get("caching", "auto" if policy.simulated else "none"))
    geo = spec.get("inference_geo", "global")
    if geo not in ("global", "us"):
        raise ValueError("inference_geo must be global or us")
    speed = spec.get("speed", "standard")
    if speed not in ("standard", "fast"):
        raise ValueError("speed must be standard or fast")
    settings = Settings(
        model=model,
        ttl=ttl,
        caching=caching,
        batch=_flag(spec, "batch"),
        geo_us=geo == "us",
        fast=speed == "fast",
        platform=platform,
        endpoint=str(
            spec.get(
                "endpoint",
                route
                or (
                    "regional"
                    if platform == "bedrock" and model.model_id.startswith("gpt-oss")
                    else "global"
                ),
            )
        ),
        region=str(spec.get("region", "us-east-1")),
    )
    errors = settings.validate()
    if errors:
        raise ValueError("; ".join(errors))
    counter = TokenCounter(
        spec.get("tokenizer", "auto"),
        spec.get("vertex_project"),
        spec.get("vertex_region"),
        platform=platform,
        provider=provider,
    )
    b = Builder(model, counter, base_dir)

    ctx = spec.get("context", {}) or {}
    prefix: list[Segment] = []
    tools = b.tools_segment(
        ctx.get("tools"),
        list(ctx.get("builtin_tools", []) or []),
        str(spec.get("tool_choice", "auto")),
    )
    if tools:
        prefix.append(tools)
    if ctx.get("system") is not None:
        prefix.append(b.segment("system", ctx["system"]))
    for kind in ("claude_md", "files"):
        for i, src in enumerate(_as_list(ctx.get(kind))):
            # A bare string here is a path, not literal text.
            src = {"file": src} if isinstance(src, str) else src
            name = (
                Path(src["file"]).name if isinstance(src, dict) and "file" in src else f"#{i + 1}"
            )
            prefix.append(b.segment(f"{kind}:{name}", src))
    if prefix:
        last = prefix[-1]
        prefix[-1] = Segment(last.label, last.tokens, last.digest, breakpoint_after=True)

    requests: list[Request] = []
    clock = 0.0
    prev_end: float | None = None
    for i, r in enumerate(spec.get("requests", []) or []):
        label = str(r.get("label", f"req{i + 1}"))
        duration = parse_duration(r.get("duration", 0))
        if duration < 0:
            raise ValueError(f"{label}: duration must be non-negative")
        if "at" in r:
            start = _parse_at(r["at"])
        elif prev_end is None:
            start = clock
        else:
            start = prev_end + parse_duration(r.get("gap", 0))
        new_input: list[Segment] = []
        kinds = {"tool_results": "tool_result", "user": "user", "attachments": "attachment"}
        for key in ("tool_results", "user", "attachments"):
            if r.get(key) is not None:
                new_input.append(b.segment(f"{label}:{key}", r[key], kind=kinds[key]))
        out_n, out_d = b.measure(r.get("output"))
        extra = _count(r.get("output_tokens", 0), "output_tokens")
        extra_d = b.measure({"tokens": extra})[1] if extra else "none"
        out_n += extra
        thinking = _count(r.get("thinking_tokens", 0), "thinking_tokens")
        thinking_d = b.measure({"tokens": thinking})[1] if thinking else "none"
        requests.append(
            Request(
                label=label,
                start=start,
                duration=duration,
                new_input=new_input,
                output_tokens=out_n + thinking,
                thinking_tokens=thinking,
                output_digest=text_digest(json.dumps([out_d, extra_d])),
                web_searches=_count(r.get("web_searches", 0), "web_searches"),
                fresh_conversation=_flag(r, "new_conversation"),
                counted=_flag(r, "counted", True),
                tool_result_only=(
                    r.get("tool_results") is not None
                    and r.get("user") is None
                    and r.get("attachments") is None
                ),
                thinking_digest=thinking_d if thinking else "",
            )
        )
        prev_end = start + duration
    if not requests:
        raise ValueError("scenario has no requests")
    return Loaded(settings, prefix, requests, counter)


def load_file(path: Path, overrides: dict[str, Any] | None = None) -> Loaded:
    import yaml

    spec = yaml.safe_load(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return load(spec, path.parent, overrides)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]
