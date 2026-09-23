"""Turn a scenario (YAML/JSON file or CLI flags) into simulator inputs.

A content source is any of:
  "literal text"
  {file: path}              text file (relative to the scenario file)
  {tokens: 1234}            a known token count
  {image: "1920x1080"}      image input, ~(w*h)/750 tokens
  [ ...sources... ]         concatenation
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .pricing import TEXT_EDITOR_TOOL_TOKENS, ModelPrice, resolve_model
from .sim import Request, Segment, Settings
from .tokens import TokenCounter, image_tokens, text_digest

_DUR = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)")


def parse_duration(value: Any) -> float:
    """Seconds from 90, "90", "1m30s", "2h", "250ms"."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    parts = _DUR.findall(text)
    if not parts or "".join(n + u for n, u in parts) != text.replace(" ", ""):
        raise ValueError(f"cannot parse duration {value!r} (use seconds or e.g. 1m30s)")
    scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * scale[u] for n, u in parts)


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
                return int(source["tokens"]), f"tokens:{source['tokens']}:{source.get('id', '')}"
            if "image" in source:
                w, h = (int(x) for x in str(source["image"]).lower().split("x"))
                return image_tokens(w, h), f"image:{source['image']}:{source.get('id', '')}"
        raise ValueError(f"unrecognized content source: {source!r}")

    def segment(self, label: str, source: Any, breakpoint_after: bool = False) -> Segment:
        n, d = self.measure(source)
        return Segment(label, n, d, breakpoint_after)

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
        exact = self.counter.count_tools(tools, m, tool_choice)
        if exact is not None:
            tokens = exact  # definitions + hidden tool-use system prompt, measured
        else:
            overhead = m.tool_prompt_any if tool_choice in {"any", "tool"} else m.tool_prompt_auto
            if overhead is None:
                overhead = 406 if tool_choice in {"any", "tool"} else 286
            tokens = (self.counter.count(body, m) if tools else 0) + overhead
        for name in builtin:
            if name == "bash":
                tokens += m.bash_tool_tokens or 325
            elif name == "text_editor":
                tokens += TEXT_EDITOR_TOOL_TOKENS
            else:
                raise ValueError(f"unknown builtin tool {name!r} (bash, text_editor)")
        return Segment("tools", tokens, text_digest(body + "|".join(builtin) + tool_choice))


def load(spec: dict[str, Any], base_dir: Path, overrides: dict[str, Any] | None = None) -> Loaded:
    spec = {**spec, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    model = resolve_model(spec.get("model", "claude-opus-5"))
    settings = Settings(
        model=model,
        ttl=str(spec.get("ttl", "5m")),
        caching=str(spec.get("caching", "auto")),
        batch=bool(spec.get("batch", False)),
        geo_us=str(spec.get("inference_geo", "global")) == "us",
        fast=str(spec.get("speed", "standard")) == "fast",
        platform=str(spec.get("platform", "anthropic")),
        endpoint=str(spec.get("endpoint", "global")),
    )
    counter = TokenCounter(
        spec.get("tokenizer", "auto"), spec.get("vertex_project"), spec.get("vertex_region")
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
        if "at" in r:
            start = _parse_at(r["at"])
        elif prev_end is None:
            start = clock
        else:
            start = prev_end + parse_duration(r.get("gap", 0))
        new_input: list[Segment] = []
        for key in ("tool_results", "user", "attachments"):
            if r.get(key) is not None:
                new_input.append(b.segment(f"{label}:{key}", r[key]))
        out_n, out_d = b.measure(r.get("output"))
        out_n += int(r.get("output_tokens", 0))
        thinking = int(r.get("thinking_tokens", 0))
        requests.append(
            Request(
                label=label,
                start=start,
                duration=duration,
                new_input=new_input,
                output_tokens=out_n + thinking,
                thinking_tokens=thinking,
                output_digest=f"{out_d}:{label}",
                web_searches=int(r.get("web_searches", 0)),
                fresh_conversation=bool(r.get("new_conversation", False)),
                counted=bool(r.get("counted", True)),
            )
        )
        prev_end = start + duration
    if not requests:
        raise ValueError("scenario has no requests")
    return Loaded(settings, prefix, requests, counter)


def load_file(path: Path, overrides: dict[str, Any] | None = None) -> Loaded:
    spec = yaml.safe_load(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return load(spec, path.parent, overrides)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]
