"""Vision accounting and scenario content-identity regressions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from prompt_cost.pricing import resolve_model
from prompt_cost.scenario import Builder, load
from prompt_cost.sim import simulate
from prompt_cost.tokens import TokenCounter, image_tokens


@pytest.mark.parametrize(
    ("width", "height", "standard", "high"),
    [
        (200, 200, 64, 64),
        (1000, 1000, 1296, 1296),
        (1092, 1092, 1521, 1521),
        (1920, 1080, 1560, 2691),
        (2000, 1500, 1564, 3888),
        (3840, 2160, 1560, 4784),
        (4096, 4096, 1521, 4761),
        (1075, 1520, 1551, 2145),
        (8000, 1, 56, 92),
        (28, 29, 2, 2),
    ],
)
def test_image_counts_follow_model_resize_limits(
    width: int, height: int, standard: int, high: int
) -> None:
    # Published vision examples plus patch boundaries, a square, a scanned page,
    # and an extreme aspect ratio that is constrained by padded edge length.
    legacy = resolve_model("claude-sonnet-4-5")
    modern = resolve_model("claude-opus-5")
    assert image_tokens(width, height, legacy) == standard
    assert image_tokens(width, height, modern) == high
    assert image_tokens(height, width, legacy) == standard
    assert image_tokens(height, width, modern) == high


@pytest.mark.parametrize(("width", "height"), [(0, 100), (100, 0), (-1, 100)])
def test_image_dimensions_must_be_positive(width: int, height: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        image_tokens(width, height, resolve_model("claude-opus-5"))


def test_api_image_scenario_preserves_dimension_estimate_provenance(tmp_path: Path) -> None:
    scenario = load(
        {
            "model": "claude-sonnet-4-5",
            "tokenizer": "api",
            "requests": [{"attachments": {"image": "4096x4096"}}],
        },
        tmp_path,
    )
    assert scenario.requests[0].new_input[0].tokens == 1521
    assert not scenario.counter.exact
    assert "count_tokens estimate on the Claude API" in scenario.counter.provenance
    assert "image dimensions with model-specific resizing" in scenario.counter.provenance
    assert "exact" not in scenario.counter.backend.lower()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-opus-5", "published bash tool constant"),
        ("claude-sonnet-5", "fallback bash tool constant"),
    ],
)
def test_builtin_tool_constants_keep_provenance_with_api_backend(
    tmp_path: Path, model: str, expected: str
) -> None:
    scenario = load(
        {
            "model": model,
            "tokenizer": "api",
            "context": {"builtin_tools": ["bash", "text_editor"]},
            "requests": [{}],
        },
        tmp_path,
    )
    assert not scenario.counter.exact
    assert expected in scenario.counter.provenance
    assert "published text editor tool constant" in scenario.counter.provenance


def test_api_counts_are_labeled_as_estimates_without_local_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raw(self: TokenCounter, text: str, model: str, *args: Any) -> int:
        return len(text) + 3

    monkeypatch.setattr(TokenCounter, "_raw", raw)
    counter = TokenCounter("api")
    assert counter.count("hello", resolve_model("claude-opus-5")) == 5
    assert not counter.exact
    assert counter.backend == "ESTIMATED: count_tokens estimate on the Claude API"


def _builder(tmp_path: Path) -> Builder:
    return Builder(resolve_model("claude-opus-5"), TokenCounter("estimate"), tmp_path)


@pytest.mark.parametrize("source", [{"tokens": 1300}, {"image": "200x200"}])
def test_unknown_content_is_distinct_unless_id_asserts_equality(
    tmp_path: Path, source: dict[str, Any]
) -> None:
    builder = _builder(tmp_path)
    count1, first = builder.measure(source)
    count2, second = builder.measure(source)
    assert count1 == count2
    assert first != second
    explicit = {**source, "id": "same content"}
    assert builder.measure(explicit) == builder.measure(explicit)
    assert builder.measure(explicit)[1] != builder.measure({**source, "id": "other content"})[1]


def test_declared_content_size_is_part_of_unknown_identity(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    assert builder.measure({"tokens": 100, "id": "x"})[1] != builder.measure(
        {"tokens": 200, "id": "x"}
    )[1]
    assert builder.measure({"image": "100x100", "id": "x"})[1] != builder.measure(
        {"image": "200x200", "id": "x"}
    )[1]


def test_identical_text_and_file_outputs_ignore_display_labels(tmp_path: Path) -> None:
    (tmp_path / "reply.txt").write_text("the same answer")
    scenario = load(
        {
            "tokenizer": "estimate",
            "requests": [
                {"label": "first", "output": "the same answer"},
                {"label": "renamed", "output": {"file": "reply.txt"}},
            ],
        },
        tmp_path,
    )
    assert scenario.requests[0].output_digest == scenario.requests[1].output_digest


def test_renaming_replayed_conversation_does_not_change_cache_cost(tmp_path: Path) -> None:
    def replay(labels: list[str]) -> list[tuple[int, int, int]]:
        scenario = load(
            {
                "tokenizer": "estimate",
                "context": {"system": {"tokens": 3000, "id": "system"}},
                "requests": [
                    {
                        "label": labels[i],
                        "user": "hello" if i % 2 == 0 else "follow up",
                        "output": "the same answer",
                        "at": i * 20,
                        "new_conversation": i == 2,
                    }
                    for i in range(4)
                ],
            },
            tmp_path,
        )
        result = simulate(scenario.prefix, scenario.requests, scenario.settings)
        return [(r.uncached, r.cache_write, r.cache_read) for r in result.rows]

    baseline = replay(["a", "b", "a", "b"])
    renamed = replay(["a", "b", "c", "d"])
    assert baseline == renamed
    assert baseline[3][1] == 0


def test_numeric_outputs_and_thinking_have_independent_unknown_identities(tmp_path: Path) -> None:
    scenario = load(
        {
            "tokenizer": "estimate",
            "requests": [
                {"label": "same", "output_tokens": 100, "thinking_tokens": 20},
                {"label": "same", "output_tokens": 100, "thinking_tokens": 20},
                {"output": "known text", "thinking_tokens": 20},
                {"output": "known text", "thinking_tokens": 40},
            ],
        },
        tmp_path,
    )
    first, second, third, fourth = scenario.requests
    assert first.output_digest != second.output_digest
    assert first.thinking_digest != second.thinking_digest
    assert third.output_digest == fourth.output_digest
    assert third.thinking_digest != fourth.thinking_digest
    assert (first.output_tokens, second.output_tokens) == (120, 120)
    assert fourth.output_tokens - third.output_tokens == 20


def test_scenario_identifies_tool_result_only_continuations(tmp_path: Path) -> None:
    scenario = load(
        {
            "tokenizer": "estimate",
            "requests": [
                {"tool_results": "result"},
                {"tool_results": "result", "user": "new instruction"},
                {"tool_results": "result", "attachments": {"image": "200x200"}},
            ],
        },
        tmp_path,
    )
    assert [r.tool_result_only for r in scenario.requests] == [True, False, False]
    assert scenario.requests[1].new_input[0].kind == "tool_result"
    assert scenario.requests[1].new_input[1].kind == "user"
    assert scenario.requests[2].new_input[1].kind == "attachment"
