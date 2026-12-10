"""Token counting using API estimates or a character heuristic.

Backends:
  api       first-party Claude API (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN
            or an ``ant auth login`` profile)
  vertex    Claude on Vertex AI via GCP ADC; project from --vertex-project or
            ANTHROPIC_VERTEX_PROJECT_ID, region from CLOUD_ML_REGION (global)
  estimate  ~4 chars/token (the pricing page's rule of thumb), x1.3 for models
            on the Claude 4.7+ tokenizer
  auto      api if an Anthropic credential is set, else vertex if a project is
            known, else estimate

count_tokens is free on both APIs and returns a model-specific estimate,
including the hidden tool-use system prompt when tools are passed. Actual
billed input can differ. Local image/tool approximations keep their provenance
even when text is counted through an API.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from typing import Any

from .pricing import ModelPrice

CHARS_PER_TOKEN = 4.0
NEW_TOKENIZER_INFLATION = 1.3
BACKENDS = ("auto", "api", "vertex", "estimate")


class TokenCounter:
    def __init__(
        self,
        method: str = "auto",
        vertex_project: str | None = None,
        vertex_region: str | None = None,
        *,
        platform: str = "anthropic",
        provider: str = "anthropic",
    ) -> None:
        if method not in BACKENDS:
            raise ValueError(f"tokenizer must be one of {', '.join(BACKENDS)} (got {method!r})")
        self.platform, self.provider = platform, provider
        if provider == "openai" and method in {"api", "vertex"}:
            raise ValueError("OpenAI token counting supports only --tokenizer estimate")
        if platform == "bedrock" and method in {"api", "vertex"}:
            raise ValueError("Bedrock token counting supports only --tokenizer estimate")
        if provider != "anthropic" and method in {"api", "vertex"}:
            raise ValueError(f"{provider} token counting supports only --tokenizer estimate")
        self.vertex_project = vertex_project or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
        self.vertex_region = vertex_region or os.environ.get("CLOUD_ML_REGION") or "global"
        if method == "auto":
            if provider != "anthropic" or platform == "bedrock":
                method = "estimate"
            elif os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
                method = "api"
            elif self.vertex_project:
                method = "vertex"
            else:
                method = "estimate"
        if method == "vertex" and not self.vertex_project:
            raise ValueError(
                "vertex tokenizer needs --vertex-project or ANTHROPIC_VERTEX_PROJECT_ID"
            )
        self.method = method
        self._client: Any = None
        self._overhead: dict[str, int] = {}
        self.used_estimate = method == "estimate"
        if method == "estimate":
            source = "character heuristic"
        elif method == "vertex":
            source = (
                f"count_tokens estimate on Vertex {self.vertex_project}/{self.vertex_region}"
            )
        else:
            source = "count_tokens estimate on the Claude API"
        if provider == "openai":
            source = "OpenAI-compatible character estimate"
        elif platform == "bedrock":
            source = "Bedrock character estimate"
        self.provenance = [source]

    @property
    def exact(self) -> bool:
        # The endpoint itself documents its result as an estimate, and our
        # additive segment counts are not measured as one rendered request.
        return False

    @property
    def backend(self) -> str:
        return "ESTIMATED: " + "; ".join(self.provenance)

    def note_estimate(self, source: str) -> None:
        """Record a local approximation used alongside the selected backend."""
        self.used_estimate = True
        if source not in self.provenance:
            self.provenance.append(source)

    def count(self, text: str, model: ModelPrice) -> int:
        if not text:
            return 0
        if self.method == "estimate":
            return estimate_tokens(text, model)
        return max(self._raw(text, model.model_id) - self._framing(model.model_id), 0)

    def count_tools(self, tools: list[Any], model: ModelPrice, tool_choice: str) -> int | None:
        """API-estimated tokens added by tools, or None for the local backend."""
        if self.method == "estimate" or not tools:
            if tools and self.provider == "openai":
                self.note_estimate("local JSON tool definition estimate")
                return estimate_tokens(json.dumps(tools, sort_keys=True), model)
            return None
        body = json.dumps(tools, sort_keys=True)
        return self._raw("a", model.model_id, body, tool_choice) - self._raw("a", model.model_id)

    def _framing(self, model_id: str) -> int:
        # count_tokens includes message framing; measure it with a one-token
        # body and subtract so segments add up cleanly.
        if model_id not in self._overhead:
            self._overhead[model_id] = self._raw("a", model_id) - 1
        return self._overhead[model_id]

    @functools.lru_cache(maxsize=4096)  # noqa: B019 - counter lives for one run
    def _raw(
        self, text: str, model_id: str, tools_json: str | None = None, tool_choice: str = "auto"
    ) -> int:
        if self._client is None:
            try:
                import anthropic

                if self.method == "vertex":
                    self._client = anthropic.AnthropicVertex(
                        project_id=self.vertex_project or "", region=self.vertex_region
                    )
                else:
                    self._client = anthropic.Anthropic()
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"cannot create {self.method} client: {exc}") from exc
        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": text}],
        }
        if tools_json:
            kwargs["tools"] = json.loads(tools_json)
            if tool_choice in {"any", "tool"}:
                kwargs["tool_choice"] = {"type": "any"}
        try:
            return int(self._client.messages.count_tokens(**kwargs).input_tokens)
        except Exception as exc:  # noqa: BLE001
            print(
                f"error: count_tokens failed on {self.method} ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            raise ValueError("token counting failed; rerun with --tokenizer estimate") from exc


def estimate_tokens(text: str, model: ModelPrice) -> int:
    return estimate_tokens_from_length(len(text), model)


def estimate_tokens_from_length(characters: int, model: ModelPrice) -> int:
    """Apply the text estimate to a Unicode character count."""
    n = characters / CHARS_PER_TOKEN
    if model.provider == "anthropic" and model.new_tokenizer:
        n *= NEW_TOKENIZER_INFLATION
    return max(round(n), 1)


def image_tokens(width: int, height: int, model: ModelPrice) -> int:
    """Dimension estimate after model-specific resizing and 28px padding.

    Claude 4.7+ uses the high-resolution tier; earlier models use standard.
    Resize to the largest aspect-preserving dimensions whose padded edges and
    patch count fit both limits, following the official reference algorithm:
    https://platform.claude.com/docs/en/build-with-claude/vision-coordinates
    This does not send image bytes to count_tokens or validate image uploads.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    max_edge, max_tokens = (2576, 4784) if model.new_tokenizer else (1568, 1568)

    def patches(w: int, h: int) -> int:
        return ((w + 27) // 28) * ((h + 27) // 28)

    def fits(w: int, h: int) -> bool:
        return (
            ((w + 27) // 28) * 28 <= max_edge
            and ((h + 27) // 28) * 28 <= max_edge
            and patches(w, h) <= max_tokens
        )

    if fits(width, height):
        return patches(width, height)
    # Search the long edge; round the short edge just as Claude's documented
    # resizing implementation does. Padding is captured by the patch count.
    long, short = max(width, height), min(width, height)
    aspect = long / short
    lo, hi = 1, long
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return patches(lo, max(round(lo / aspect), 1))


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
