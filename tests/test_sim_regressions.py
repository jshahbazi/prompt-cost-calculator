"""Regressions for conversation blocks and policy comparison assumptions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_cost.cli import main
from prompt_cost.pricing import resolve_model
from prompt_cost.report import render_sim, sim_json
from prompt_cost.scenario import load
from prompt_cost.sim import Segment, Settings, policy_comparisons, price_usage, simulate, what_if


@pytest.mark.parametrize(
    "model", ["claude-sonnet-4-5", "claude-sonnet-4-0", "claude-opus-4-1", "claude-haiku-4-5"]
)
def test_legacy_thinking_survives_tools_until_user_turn(model: str, tmp_path: Path) -> None:
    loaded = load(
        {
            "model": model,
            "tokenizer": "estimate",
            "context": {"system": {"tokens": 5000}},
            "requests": [
                {"user": {"tokens": 100}, "output_tokens": 100, "thinking_tokens": 1000},
                {
                    "gap": "30s",
                    "tool_results": {"tokens": 100},
                    "output_tokens": 50,
                    "thinking_tokens": 200,
                },
                {"gap": "30s", "tool_results": {"tokens": 100}},
                {"gap": "30s", "user": {"tokens": 100}},
            ],
        },
        tmp_path,
    )
    rows = simulate(loaded.prefix, loaded.requests, loaded.settings).rows
    assert [r.total_input for r in rows] == [5100, 6300, 6650, 5550]
    assert [r.cache_read for r in rows] == [0, 5100, 6300, 5100]
    assert [r.cache_write for r in rows] == [5100, 1200, 350, 450]
    expected = price_usage(loaded.settings.model, read=5100, write_5m=1200, output=250)
    assert rows[1].cost == pytest.approx(expected)


def test_modern_thinking_is_retained_with_ordinary_user_content(tmp_path: Path) -> None:
    loaded = load(
        {
            "tokenizer": "estimate",
            "context": {"system": {"tokens": 5000}},
            "requests": [
                {"user": {"tokens": 100}, "output_tokens": 100, "thinking_tokens": 1000},
                {"user": {"tokens": 100}},
            ],
        },
        tmp_path,
    )
    assert simulate(loaded.prefix, loaded.requests, loaded.settings).rows[1].total_input == 6300


def test_mixed_tool_and_user_content_removes_legacy_thinking(tmp_path: Path) -> None:
    loaded = load(
        {
            "model": "claude-sonnet-4-5",
            "tokenizer": "estimate",
            "requests": [
                {"user": {"tokens": 100}, "output_tokens": 50, "thinking_tokens": 1000},
                {"tool_results": {"tokens": 100}, "user": {"tokens": 10}},
            ],
        },
        tmp_path,
    )
    assert simulate(loaded.prefix, loaded.requests, loaded.settings).rows[1].total_input == 260


def test_batch_comparison_exposes_assumptions_and_all_miss_cost(tmp_path: Path) -> None:
    loaded = load(
        {
            "tokenizer": "estimate",
            "context": {"system": {"tokens": 5000}},
            "requests": [
                {"at": start, "new_conversation": True, "user": {"tokens": 100, "id": "same"}}
                for start in (0, 30, 60)
            ],
        },
        tmp_path,
    )
    result = simulate(loaded.prefix, loaded.requests, loaded.settings)
    details = policy_comparisons(loaded.prefix, loaded.requests, loaded.settings)
    totals = what_if(loaded.prefix, loaded.requests, loaded.settings)
    batch = details["batch (50% off)"]
    write = price_usage(loaded.settings.model, write_5m=5100, batch=True)["total"]
    read = price_usage(loaded.settings.model, read=5100, batch=True)["total"]
    assert batch.total == pytest.approx(write + 2 * read)
    assert batch.cold_cache_total == pytest.approx(3 * write)
    assert any("best-effort" in w for w in batch.warnings)
    assert any("optimistic" in w for w in batch.warnings)
    assert details["no caching"].cold_cache_total is None
    assert totals == {name: detail.total for name, detail in details.items()}
    data = sim_json(result, totals, False, details)
    assert data["what_if_details"]["batch (50% off)"]["warnings"] == batch.warnings
    rendered = render_sim(result, totals, "estimated", [], details)
    assert "Every request misses cache" in rendered
    assert "optimistic" in rendered


def test_default_cli_keeps_batch_caveats_and_numeric_totals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario = tmp_path / "scenario.json"
    scenario.write_text(
        json.dumps({"tokenizer": "estimate", "requests": [{"user": "hello"}]}),
    )
    assert main(["session", str(scenario), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data["what_if"]["batch (50% off)"], float)
    assert data["what_if_details"]["batch (50% off)"]["warnings"]
    assert data["exact_tokens"] is False
    assert data["token_provenance"]


def test_no_what_if_suppresses_comparison_details(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(["estimate", "--prompt", "hello", "--tokenizer", "estimate", "--json", "--no-what-if"])
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["what_if"] is None
    assert data["what_if_details"] is None


@pytest.mark.parametrize(
    ("platform", "endpoint", "multiplier"),
    [
        ("anthropic", "global", 1.0),
        ("vertex", "global", 1.0),
        ("vertex", "us", 1.1),
        ("vertex", "eu", 1.1),
    ],
)
def test_sonnet_55_current_published_rates(
    platform: str,
    endpoint: str,
    multiplier: float,
) -> None:
    model = resolve_model("claude-sonnet-5-5")
    parts = price_usage(
        model,
        uncached=10**6,
        write_5m=10**6,
        write_1h=10**6,
        read=10**6,
        output=10**6,
        platform=platform,
        endpoint=endpoint,
    )
    assert parts == pytest.approx(
        {
            "input": 2 * multiplier,
            "cache_write": 6.5 * multiplier,
            "cache_read": 0.2 * multiplier,
            "output": 10 * multiplier,
            "web_search": 0,
            "total": 18.7 * multiplier,
        }
    )


def test_sonnet_55_uses_512_token_cache_minimum(tmp_path: Path) -> None:
    for tokens, expected_write in [(511, 0), (512, 512)]:
        loaded = load(
            {
                "model": "claude-sonnet-5-5",
                "tokenizer": "estimate",
                "requests": [{"user": {"tokens": tokens}}],
            },
            tmp_path,
        )
        row = simulate(loaded.prefix, loaded.requests, loaded.settings).rows[0]
        assert row.cache_write == expected_write


@pytest.mark.parametrize("change", ["tokens", "kind"])
def test_direct_segment_digest_does_not_hide_token_or_block_changes(
    change: str,
    tmp_path: Path,
) -> None:
    loaded = load(
        {
            "tokenizer": "estimate",
            "requests": [
                {"at": 0, "user": {"tokens": 1000}},
                {"at": 30, "new_conversation": True, "user": {"tokens": 1000}},
            ],
        },
        tmp_path,
    )
    loaded.requests[0].new_input = [Segment("a", 1000, "same", kind="user")]
    loaded.requests[1].new_input = [
        Segment(
            "b",
            2000 if change == "tokens" else 1000,
            "same",
            kind="tool_result" if change == "kind" else "user",
        )
    ]
    rows = simulate([], loaded.requests, Settings(loaded.settings.model)).rows
    assert rows[1].cache_read == 0
    assert rows[1].cache_write == rows[1].total_input


def test_haiku_5_5_prompt_length_pricing_boundary() -> None:
    model = resolve_model("claude-haiku-5-5")
    # "over 100,000 tokens": exactly 100K stays at the short-context rates.
    assert price_usage(model, uncached=99_999)["input"] == pytest.approx(0.0099999)
    assert price_usage(model, uncached=100_000)["input"] == pytest.approx(0.01)
    assert price_usage(model, uncached=100_001)["input"] == pytest.approx(0.0500005)
    # Cache reads and writes count toward the prompt length.
    mixed = price_usage(model, uncached=60_000, read=40_001)
    assert mixed["input"] == pytest.approx(0.03)
    assert mixed["cache_read"] == pytest.approx(0.00200005)
    # Every category uses the long rates, with the usual modifiers on top.
    assert price_usage(model, write_1h=100_001)["cache_write"] == pytest.approx(0.100001)
    assert price_usage(model, uncached=100_001, batch=True)["input"] == pytest.approx(0.02500025)
    assert price_usage(model, uncached=100_001, geo_us=True)["input"] == pytest.approx(
        0.05500055
    )
    assert price_usage(model, uncached=100_001, output=1_000_000)["output"] == pytest.approx(
        2.5
    )


def test_vertex_haiku_5_5_prompt_band() -> None:
    model = resolve_model("claude-haiku-5-5")
    # Vertex uses ">= 100K" (the first-party rule is "> 100K").
    assert price_usage(model, platform="vertex", uncached=99_999)["input"] == pytest.approx(
        0.0099999
    )
    assert price_usage(model, platform="vertex", uncached=100_000)["input"] == pytest.approx(0.05)
    assert price_usage(model, platform="vertex", uncached=100_001)[
        "input"
    ] == pytest.approx(0.0500005)
    assert price_usage(
        model, platform="vertex", endpoint="us", uncached=100_000
    )["input"] == pytest.approx(0.055)
    assert price_usage(model, platform="vertex", uncached=100_000, batch=True)[
        "input"
    ] == pytest.approx(0.025)


@pytest.mark.parametrize(
    "prompt,input_rate,output_rate",
    [(199_999, 3, 15), (200_000, 6, 22.5), (200_001, 6, 22.5)],
)
def test_vertex_sonnet_4_5_prompt_band(prompt: int, input_rate: float, output_rate: float) -> None:
    model = resolve_model("claude-sonnet-4-5")
    priced = price_usage(model, platform="vertex", uncached=prompt, output=1000)
    assert priced["input"] == pytest.approx(prompt * input_rate / 1_000_000)
    assert priced["output"] == pytest.approx(output_rate / 1000)
