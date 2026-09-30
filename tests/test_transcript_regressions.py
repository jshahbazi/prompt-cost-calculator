"""Billing completeness, streaming usage, and per-model fallback regressions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prompt_cost.pricing import resolve_model
from prompt_cost.report import render_transcript, transcript_json
from prompt_cost.sim import price_usage
from prompt_cost.transcript import TranscriptResult, load_transcript


def _line(usage: dict[str, Any], model: str = "claude-opus-5", mid: str = "m1") -> str:
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": "2026-09-01T10:00:00Z",
            "message": {"id": mid, "model": model, "usage": usage},
        }
    )


def _load(tmp_path: Path, *lines: str, **settings: Any) -> TranscriptResult:
    session = tmp_path / "session.jsonl"
    session.write_text("\n".join(lines))
    return load_transcript(session, **settings)


def _fallback_usage() -> dict[str, Any]:
    return {
        "input_tokens": 2,
        "cache_read_input_tokens": 77565,
        "output_tokens": 1391,
        "iterations": [
            {
                "model": "claude-fable-5",
                "input_tokens": 2,
                "cache_read_input_tokens": 80520,
                "cache_creation_input_tokens": 2289,
                "cache_creation": {"ephemeral_1h_input_tokens": 2289},
                "output_tokens": 351,
            },
            {
                "model": "claude-opus-4-8",
                "input_tokens": 2,
                "cache_read_input_tokens": 77565,
                "cache_creation_input_tokens": 0,
                "output_tokens": 1391,
            },
        ],
    }


def test_single_iteration_is_authoritative_not_added_to_top_level(tmp_path: Path) -> None:
    usage = {
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 500,
        "iterations": [
            {
                "model": "claude-opus-5",
                "input_tokens": 123,
                "cache_creation_input_tokens": 20000,
                "cache_read_input_tokens": 15000,
                "output_tokens": 500,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 5000,
                    "ephemeral_1h_input_tokens": 15000,
                },
            }
        ],
    }
    result = _load(tmp_path, _line(usage))
    row = result.rows[0]
    assert (row.uncached, row.write_5m, row.write_1h, row.read, row.output) == (
        123,
        5000,
        15000,
        15000,
        500,
    )
    expected = (123 * 5 + 5000 * 6.25 + 15000 * 10 + 15000 * 0.5 + 500 * 25) / 1e6
    assert result.total("total") == pytest.approx(expected)
    assert result.complete


def test_stream_deltas_preserve_and_update_iteration_usage(tmp_path: Path) -> None:
    first = {
        "output_tokens": 100,
        "iterations": [
            {
                "input_tokens": 3,
                "cache_creation_input_tokens": 5000,
                "cache_creation": {"ephemeral_1h_input_tokens": 5000},
                "output_tokens": 100,
            }
        ],
    }
    result = _load(tmp_path, _line(first), _line({"output_tokens": 400}))
    row = result.rows[0]
    assert len(result.rows) == 1
    assert (row.uncached, row.write_1h, row.write_5m, row.output) == (3, 5000, 0, 400)
    assert not result.warnings


def test_partial_snapshot_preserves_nested_cache_ttl_details(tmp_path: Path) -> None:
    first = {
        "input_tokens": 3,
        "cache_creation_input_tokens": 5000,
        "cache_creation": {"ephemeral_1h_input_tokens": 5000},
        "output_tokens": 10,
    }
    second = {"input_tokens": 3, "cache_creation_input_tokens": 5000, "output_tokens": 100}
    result = _load(tmp_path, _line(first), _line(second))
    assert (result.rows[0].write_1h, result.rows[0].write_5m) == (5000, 0)
    assert result.rows[0].output == 100
    assert not result.warnings


@pytest.mark.parametrize("final_iterations", [False, True])
def test_streamed_fallback_does_not_inherit_previous_model_counters(
    tmp_path: Path, final_iterations: bool
) -> None:
    first = {
        "input_tokens": 1000,
        "output_tokens": 400,
        "iterations": [{"model": "claude-fable-5", "input_tokens": 1000, "output_tokens": 400}],
    }
    final = {
        "input_tokens": 20,
        "output_tokens": 30,
        "iterations": [
            {"model": "claude-fable-5", "input_tokens": 1000, "output_tokens": 400},
            # Some final iteration fields are omitted, so its own top-level
            # counters supply them without carrying the previous model's 400.
            {"model": "claude-opus-4-8", "input_tokens": 20},
        ],
    }
    if not final_iterations:
        del final["iterations"]
    result = _load(tmp_path, _line(first, "claude-fable-5"), _line(final, "claude-opus-4-8"))
    attempts = result.rows[0].attempts
    assert [a.output for a in attempts] == [400, 30]
    assert [a.uncached for a in attempts] == [1000, 20]
    assert result.uncached_equivalent() == pytest.approx(
        (1000 * 10 + 400 * 50 + 20 * 5 + 30 * 25) / 1e6
    )


def test_fallback_no_cache_comparison_and_report_keep_model_identity(tmp_path: Path) -> None:
    result = _load(tmp_path, _line(_fallback_usage(), "claude-opus-4-8"))
    row = result.rows[0]
    assert [a.model for a in row.attempts] == ["claude-fable-5", "claude-opus-4-8"]
    # Both models' original input and output remain at their own list rates.
    expected = ((2 + 80520 + 2289) * 10 + 351 * 50 + (2 + 77565) * 5 + 1391 * 25) / 1e6
    assert result.uncached_equivalent() == pytest.approx(1.26827)
    assert result.uncached_equivalent() == pytest.approx(expected)
    text = render_transcript(result, per_request=False)
    assert "claude-fable-5" in text
    assert "claude-opus-4-8" in text
    assert "attempts" in text
    exported = transcript_json(result)
    assert len(exported["requests"][0]["attempts"]) == 2


def test_attempt_specific_modifiers_and_searches_apply_to_both_comparisons(tmp_path: Path) -> None:
    usage = {
        "service_tier": "standard",
        "server_tool_use": {"web_search_requests": 2},
        "iterations": [
            {
                "model": "claude-opus-5",
                "input_tokens": 100,
                "cache_read_input_tokens": 2000,
                "output_tokens": 20,
                "speed": "fast",
                "server_tool_use": {"web_search_requests": 1},
            },
            {
                "model": "claude-sonnet-5",
                "input_tokens": 50,
                "cache_read_input_tokens": 2000,
                "output_tokens": 30,
                "service_tier": "batch",
            },
        ],
    }
    result = _load(tmp_path, _line(usage, "claude-sonnet-5"))
    expected = price_usage(
        resolve_model("claude-opus-5"), uncached=2100, output=20, fast=True, web_searches=1
    )["total"]
    expected += price_usage(
        resolve_model("claude-sonnet-5"), uncached=2050, output=30, batch=True, web_searches=2
    )["total"]
    assert result.uncached_equivalent() == pytest.approx(expected)
    assert result.rows[0].web_searches == 3


def test_all_unpriced_billable_requests_report_incomplete(tmp_path: Path) -> None:
    result = _load(tmp_path, _line({"input_tokens": 1000, "output_tokens": 200}, "future-model"))
    assert result.rows == []
    assert result.skipped == {"future-model": 1}
    assert not result.complete
    text = render_transcript(result, per_request=False)
    assert "INCOMPLETE" in text
    assert "future-model x1" in text
    assert "No billable assistant messages found" not in text
    data = transcript_json(result)
    assert data["status"] == "incomplete"
    assert data["complete"] is False
    assert data["warnings"]


def test_known_fallback_is_priced_when_final_model_is_unknown(tmp_path: Path) -> None:
    usage = _fallback_usage()
    usage["iterations"][-1]["model"] = "future-model"
    result = _load(tmp_path, _line(usage, "future-model"))
    assert not result.complete
    assert result.skipped == {"future-model": 1}
    assert len(result.rows) == 1
    assert result.rows[0].complete is False
    assert result.rows[0].attempts[0].model == "claude-fable-5"
    assert result.total("total") == pytest.approx((2 * 10 + 2289 * 20 + 80520 + 351 * 50) / 1e6)
    assert result.uncached_equivalent() == pytest.approx((82811 * 10 + 351 * 50) / 1e6)


def test_unknown_fallback_is_skipped_without_hiding_known_final(tmp_path: Path) -> None:
    usage = _fallback_usage()
    usage["iterations"][0]["model"] = "future-model"
    result = _load(tmp_path, _line(usage, "claude-opus-4-8"))
    assert not result.complete
    assert result.skipped == {"future-model": 1}
    assert result.total("total") == pytest.approx((2 * 5 + 77565 * 0.5 + 1391 * 25) / 1e6)
    assert any("future-model" in warning for warning in transcript_json(result)["warnings"])


def test_zero_usage_unknown_model_does_not_mark_bill_incomplete(tmp_path: Path) -> None:
    result = _load(tmp_path, _line({"input_tokens": 0, "output_tokens": 0}, "future-model"))
    assert result.complete
    assert result.skipped == {}


def test_json_includes_missing_cache_split_pricing_warning(tmp_path: Path) -> None:
    result = _load(tmp_path, _line({"cache_creation_input_tokens": 5000, "output_tokens": 10}))
    assert result.complete
    data = transcript_json(result)
    assert any("priced as 5m" in warning for warning in data["warnings"])
    assert data["requests"][0]["write_5m"] == 5000


def test_unsupported_platform_model_is_unpriced_not_estimated(tmp_path: Path) -> None:
    result = _load(tmp_path, _line({"input_tokens": 1000}, "claude-opus-4-1"), platform="vertex")
    assert not result.complete
    assert result.rows == []
    assert result.skipped == {"claude-opus-4-1": 1}
    assert result.total("total") == 0
    assert any("not on the Vertex AI price list" in warning for warning in result.warnings)


def test_action_result_reconciles_fallback_attempts_at_each_models_rate(tmp_path: Path) -> None:
    usage = _fallback_usage()
    final = {
        "type": "result",
        "modelUsage": {
            "claude-fable-5": {
                "inputTokens": 2,
                "cacheCreationInputTokens": 2289,
                "cacheReadInputTokens": 80520,
                "outputTokens": 500,
            },
            "claude-opus-4-8": {
                "inputTokens": 2,
                "cacheReadInputTokens": 77565,
                "outputTokens": 1500,
            },
        },
    }
    session = tmp_path / "claude-execution-output.json"
    session.write_text(json.dumps([json.loads(_line(usage, "claude-opus-4-8")), final]))
    result = load_transcript(session)
    assert len(result.rows) == 1
    assert [(r.model, r.output, r.total_input) for r in result.reconciliation] == [
        ("claude-fable-5", 149, 0),
        ("claude-opus-4-8", 109, 0),
    ]
    assert {r.stream for r in result.reconciliation} == {"reconciliation"}
    extra_output = (149 * 50 + 109 * 25) / 1e6
    assert result.total("total") == pytest.approx(result.rows[0].cost["total"] + extra_output)
    assert result.uncached_equivalent() == pytest.approx(1.26827 + extra_output)
    assert result.tokens("output") == 2000
    report = render_transcript(result, per_request=False)
    assert "reconciliation" in report
    assert "claude-fable-5" in report and "claude-opus-4-8" in report


@pytest.mark.parametrize(
    ("model", "platform"),
    [("future-model", "anthropic"), ("claude-opus-4-1", "vertex")],
)
def test_result_only_unpriced_usage_reports_incomplete(
    tmp_path: Path, model: str, platform: str
) -> None:
    final = {
        "type": "result",
        "modelUsage": {model: {"inputTokens": 1000, "outputTokens": 200}},
    }
    result = _load(tmp_path, json.dumps(final), platform=platform)
    assert result.priced_rows == []
    assert result.skipped == {model: 1}
    assert not result.complete
    report = render_transcript(result, per_request=False)
    assert "INCOMPLETE" in report and model in report


def test_result_zero_usage_unknown_model_does_not_mark_bill_incomplete(tmp_path: Path) -> None:
    final = {"type": "result", "modelUsage": {"future-model": {"outputTokens": 0}}}
    result = _load(tmp_path, json.dumps(final))
    assert result.complete and result.skipped == {}
