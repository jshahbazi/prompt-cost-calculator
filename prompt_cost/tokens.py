"""Token counting: exact via the count_tokens API, or a labeled estimate.

Backends:
  api       first-party Claude API (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN
            or an ``ant auth login`` profile)
  vertex    Claude on Vertex AI via GCP ADC; project from --vertex-project or
            ANTHROPIC_VERTEX_PROJECT_ID, region from CLOUD_ML_REGION (global)
  estimate  ~4 chars/token (the pricing page's rule of thumb), x1.3 for models
            on the Claude 4.7+ tokenizer
  auto      api if an Anthropic credential is set, else vertex if a project is
            known, else estimate

count_tokens is free on both APIs and exact per model, including the hidden
tool-use system prompt when tools are passed.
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
    ) -> None:
        if method not in BACKENDS:
            raise ValueError(f"tokenizer must be one of {', '.join(BACKENDS)} (got {method!r})")
        self.vertex_project = vertex_project or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
        self.vertex_region = vertex_region or os.environ.get("CLOUD_ML_REGION") or "global"
        if method == "auto":
            if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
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

    @property
    def exact(self) -> bool:
        return not self.used_estimate

    @property
    def backend(self) -> str:
        if self.used_estimate:
            return "ESTIMATED from characters (pass --tokenizer vertex/api for exact counts)"
        if self.method == "vertex":
            return f"exact (count_tokens on Vertex {self.vertex_project}/{self.vertex_region})"
        return "exact (count_tokens on the Claude API)"

    def count(self, text: str, model: ModelPrice) -> int:
        if not text:
            return 0
        if self.method == "estimate":
            return estimate_tokens(text, model)
        return max(self._raw(text, model.model_id) - self._framing(model.model_id), 0)

    def count_tools(self, tools: list[Any], model: ModelPrice, tool_choice: str) -> int | None:
        """Exact tokens added by ``tools`` (definitions + tool-use system
        prompt), or None when counting is estimated."""
        if self.method == "estimate" or not tools:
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
    n = len(text) / CHARS_PER_TOKEN
    if model.new_tokenizer:
        n *= NEW_TOKENIZER_INFLATION
    return max(round(n), 1)


def image_tokens(width: int, height: int) -> int:
    """Vision cost formula from the docs: tokens ~= (width * height) / 750."""
    return max(round(width * height / 750), 1)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
