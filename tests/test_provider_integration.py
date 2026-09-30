"""Provider integration checks for estimates, simulations and CLI reports."""

import json
from pathlib import Path
from urllib.parse import urlparse

import pytest

from prompt_cost.cli import main
from prompt_cost.pricing import resolve_model
from prompt_cost.scenario import load
from prompt_cost.sim import Request, Segment, Settings, policy_comparisons, simulate
from prompt_cost.tokens import TokenCounter


def test_openai_defaults_are_provider_specific(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    loaded = load({"platform": "openai", "requests": [{"user": "hello"}]}, Path.cwd())
    assert loaded.settings.model.model_id == "gpt-6.1-sol"
    assert loaded.settings.ttl == "30m"
    assert loaded.counter.method == "estimate"
    assert loaded.counter.provenance == ["OpenAI-compatible character estimate"]


def test_bedrock_counting_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    counter = TokenCounter(platform="bedrock")
    assert counter.method == "estimate"
    with pytest.raises(ValueError, match="Bedrock"):
        TokenCounter("api", platform="bedrock")


def test_openai_simulation_prices_30m_writes_and_drops_reasoning() -> None:
    model = resolve_model("gpt-6.1-sol")
    settings = Settings(model, ttl="30m", platform="openai")
    prefix = [Segment("system", 2000, "s", breakpoint_after=True)]
    requests = [
        Request("a", 0, 0, [Segment("user", 100, "a")], 150, thinking_tokens=50),
        Request("b", 1000, 0, [Segment("tool", 100, "b")], 0, tool_result_only=True),
    ]
    result = simulate(prefix, requests, settings)
    assert result.rows[0].cache_write == 2100
    assert result.rows[0].cost["cache_write"] == pytest.approx(2100 * 2.5 / 1e6)
    assert result.rows[1].cache_read == 2100
    assert result.rows[1].total_input == 2300
    assert result.rows[1].cost["cache_read"] == pytest.approx(2100 * 0.1 / 1e6)
    assert any("Reasoning" in w for w in result.warnings)
    comparisons = policy_comparisons(prefix, requests, settings)
    assert "30m TTL" in comparisons
    assert "5m TTL" not in comparisons
    assert "1h TTL" not in comparisons


def test_older_openai_estimates_default_to_no_cache() -> None:
    loaded = load({"model": "gpt-4o", "requests": [{"user": {"tokens": 2000}}]}, Path.cwd())
    assert loaded.settings.platform == "openai"
    assert loaded.settings.caching == "none"
    result = simulate(loaded.prefix, loaded.requests, loaded.settings)
    assert result.rows[0].uncached == 2000
    assert result.rows[0].cache_write == 0
    with pytest.raises(ValueError, match="cache simulation"):
        load({"model": "gpt-4o", "caching": "auto", "requests": [{"user": "hi"}]}, Path.cwd())


def test_openai_tools_do_not_receive_claude_overhead() -> None:
    tools = [{"type": "function", "name": "hello", "parameters": {"type": "object"}}]
    loaded = load(
        {"model": "gpt-6.1-sol", "context": {"tools": tools}, "requests": [{"user": "hi"}]},
        Path.cwd(),
    )
    assert loaded.prefix[0].tokens == round(len(json.dumps(tools, sort_keys=True)) / 4)
    assert "local JSON tool definition estimate" in loaded.counter.provenance
    with pytest.raises(ValueError, match="built-in"):
        load(
            {
                "model": "gpt-6.1-sol",
                "context": {"builtin_tools": ["bash"]},
                "requests": [{"user": "hi"}],
            },
            Path.cwd(),
        )
    with pytest.raises(ValueError, match="image dimensions"):
        load({"model": "gpt-6.1-sol", "requests": [{"user": {"image": "512x512"}}]}, Path.cwd())


def test_openai_estimate_and_models_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "estimate",
                "--platform",
                "openai",
                "--prompt",
                "hello",
                "--output-tokens",
                "100",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["settings"]["platform"] == "openai"
    assert result["settings"]["ttl"] == "30m"
    assert result["exact_tokens"] is False
    source_url = urlparse(result["pricing_source"].split()[0])
    assert source_url.scheme == "https"
    assert source_url.hostname == "developers.openai.com"
    assert main(["models", "--platform", "openai"]) == 0
    assert "gpt-6.1-sol" in capsys.readouterr().out


def test_bedrock_estimate_and_models_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "estimate",
                "--model",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
                "--prompt",
                "hello",
                "--output-tokens",
                "100",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["settings"]["platform"] == "bedrock"
    assert result["settings"]["endpoint"] == "regional"
    assert result["totals"]["total"] == pytest.approx(0.0005511)
    assert main(["models", "--platform", "bedrock", "--endpoint", "regional"]) == 0
    assert "gpt-oss-120b" in capsys.readouterr().out


def test_bedrock_usage_examples_cli(capsys: pytest.CaptureFixture[str]) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    for fixture, endpoint, model, cost in (
        ("openai_usage.json", "us", "gpt-6.1-sol", 0.003685),
        ("bedrock_oss_usage.json", "regional", "gpt-oss-120b", 0.00042),
    ):
        assert (
            main(
                [
                    "usage",
                    str(examples / fixture),
                    "--platform",
                    "bedrock",
                    "--endpoint",
                    endpoint,
                    "--json",
                ]
            )
            == 0
        )
        result = json.loads(capsys.readouterr().out)
        assert result["complete"]
        assert result["requests"][0]["model"] == model
        assert result["endpoint"] == endpoint
        assert result["total"] == pytest.approx(cost)


def test_usage_cli_prices_response_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "response.json"
    path.write_text(
        json.dumps(
            {
                "model": "gpt-6.1-sol",
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 500},
                    "output_tokens": 100,
                    "output_tokens_details": {"reasoning_tokens": 20},
                },
            }
        )
    )
    assert main(["usage", str(path), "--platform", "openai", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["complete"]
    assert result["requests"][0]["cost"]["total"] == pytest.approx(0.00335)
    assert main(["usage", str(path), "--platform", "openai"]) == 0
    assert "Cost breakdown" in capsys.readouterr().out


def test_invalid_provider_combinations_exit_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(["estimate", "--platform", "anthropic", "--model", "gpt-6.1-sol", "--prompt", "hello"])
        == 2
    )
    assert "error:" in capsys.readouterr().err
    assert main(["estimate", "--platform", "openai", "--prompt", "hello", "--ttl", "1h"]) == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["output_tokens", "thinking_tokens", "web_searches"])
@pytest.mark.parametrize("value", [-1, 1.5, True, "100"])
def test_scenario_rejects_invalid_request_counters(field: str, value: object) -> None:
    # A negative thinking count used to cancel visible output before billing.
    with pytest.raises(ValueError, match="non-negative integer"):
        load(
            {"model": "gpt-6.1-sol", "requests": [{"user": "hi", field: value}]},
            Path.cwd(),
        )


@pytest.mark.parametrize("value", [-100, 1.5, True, "100"])
def test_scenario_rejects_invalid_segment_counts(value: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        load(
            {
                "model": "gpt-6.1-sol",
                "requests": [{"user": {"tokens": value}, "attachments": {"tokens": 2100}}],
            },
            Path.cwd(),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("speed", "flex"), ("inference_geo", "eu"), ("batch", "false")],
)
def test_scenario_rejects_unknown_billing_settings(field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        load({"model": "gpt-6.1-sol", field: value, "requests": [{"user": "hi"}]}, Path.cwd())


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf"), "inf", True])
def test_scenario_rejects_invalid_request_durations(duration: object) -> None:
    with pytest.raises(ValueError, match="duration"):
        load(
            {"model": "gpt-6.1-sol", "requests": [{"user": "hi", "duration": duration}]},
            Path.cwd(),
        )


def test_bedrock_reconciliation_preserves_source_region(tmp_path: Path) -> None:
    from prompt_cost.transcript import load_transcript

    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "result",
                    "modelUsage": {"claude-opus-5-5": {"inputTokens": 1000, "outputTokens": 100}},
                }
            ]
        )
    )
    # Opus 5.5's in-region route is available only in Northern Virginia.
    result = load_transcript(path, platform="bedrock", endpoint="regional", region="us-east-2")
    assert not result.complete
    assert result.skipped == {"claude-opus-5-5": 1}
    assert result.total("total") == 0
    assert any("us-east-2" in w for w in result.warnings)


def test_unsupported_bedrock_reconciliation_remains_incomplete(tmp_path: Path) -> None:
    from prompt_cost.transcript import load_transcript

    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "result",
                    "modelUsage": {
                        "claude-sonnet-4-5": {"inputTokens": 200001, "outputTokens": 100}
                    },
                }
            ]
        )
    )
    result = load_transcript(path, platform="bedrock")
    assert not result.complete
    assert result.total("total") == 0
    assert any("long-context" in w for w in result.warnings)


def test_transcript_does_not_misread_openai_counters(tmp_path: Path) -> None:
    from prompt_cost.transcript import load_transcript

    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            [
                {
                    "type": "result",
                    "modelUsage": {"gpt-6-sol": {"inputTokens": 1000, "outputTokens": 100}},
                }
            ]
        )
    )
    result = load_transcript(path, platform="bedrock")
    assert not result.complete
    assert result.skipped == {"gpt-6-sol": 1}
    assert any("use usage" in w for w in result.warnings)
