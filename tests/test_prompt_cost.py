"""Unit tests for the prompt cost calculator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_cost.cli import main
from prompt_cost.pricing import resolve_model
from prompt_cost.scenario import load, parse_duration
from prompt_cost.sim import Request, Segment, Settings, price_usage, simulate
from prompt_cost.transcript import load_transcript

OPUS5 = resolve_model("claude-opus-5")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("claude-opus-5", "claude-opus-5"),
        ("claude-opus-5[1m]", "claude-opus-5"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("claude-opus-4-5@20251101", "claude-opus-4-5"),
        ("us.anthropic.claude-opus-4-8-v1:0", "claude-opus-4-8"),
        ("claude-opus-4-20250514", "claude-opus-4-0"),
        ("claude-3-5-haiku-20241022", "claude-3-5-haiku"),
    ],
)
def test_resolve_model_accepts_platform_spellings(raw: str, expected: str) -> None:
    assert resolve_model(raw).model_id == expected


def test_resolve_model_rejects_unknown() -> None:
    with pytest.raises(KeyError):
        resolve_model("gpt-5")


def test_price_usage_matches_published_rates() -> None:
    # 1M of each category on Claude Opus 5 at list price.
    parts = price_usage(
        OPUS5, uncached=10**6, write_5m=10**6, write_1h=10**6, read=10**6, output=10**6
    )
    assert parts["input"] == pytest.approx(5.0)
    assert parts["cache_write"] == pytest.approx(6.25 + 10.0)
    assert parts["cache_read"] == pytest.approx(0.5)
    assert parts["output"] == pytest.approx(25.0)


def test_price_usage_stacks_fast_geo_and_special_cache_read() -> None:
    fast = price_usage(OPUS5, write_1h=10**6, read=10**6, output=10**6, fast=True, geo_us=True)
    # Fast base $10/$50; cache multipliers on top; then 1.1x on everything.
    assert fast["cache_write"] == pytest.approx(20.0 * 1.1)
    assert fast["cache_read"] == pytest.approx(1.0 * 1.1)
    assert fast["output"] == pytest.approx(50.0 * 1.1)
    fable = price_usage(resolve_model("claude-fable-5-1"), read=10**6, batch=True)
    assert fable["cache_read"] == pytest.approx(0.25 * 0.5)
    searches = price_usage(OPUS5, web_searches=3, batch=True)
    assert searches["web_search"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("raw", "seconds"), [(90, 90), ("90", 90), ("1m30s", 90), ("2h", 7200), ("250ms", 0.25)]
)
def test_parse_duration(raw: object, seconds: float) -> None:
    assert parse_duration(raw) == pytest.approx(seconds)


def test_parse_duration_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_duration("5 minutes")


def _prefix(tokens: int = 5000) -> list[Segment]:
    return [Segment("system", tokens, "sys", breakpoint_after=True)]


def _req(
    label: str,
    start: float,
    duration: float = 10,
    user: int = 100,
    out: int = 200,
    thinking: int = 0,
    fresh: bool = False,
) -> Request:
    return Request(
        label,
        start,
        duration,
        [Segment(f"{label}:user", user, f"u:{label}")],
        out + thinking,
        thinking_tokens=thinking,
        output_digest=f"o:{label}",
        fresh_conversation=fresh,
    )


def test_second_request_inside_ttl_reads_whole_prior_prompt() -> None:
    res = simulate(_prefix(), [_req("a", 0), _req("b", 60)], Settings(OPUS5))
    a, b = res.rows
    assert (a.cache_read, a.cache_write, a.uncached) == (0, 5100, 0)
    # b re-reads a's full prompt; writes only a's output + its own new turn.
    assert b.cache_read == 5100
    assert b.cache_write == 200 + 100
    assert b.cache_event.startswith("hit")


def test_ttl_runs_from_request_start_not_end() -> None:
    # a starts at 0 and runs 4m; b starts 90s after a finished = 5m30s after
    # a started, so the 5m entry is gone even though the idle gap was 90s.
    res = simulate(_prefix(), [_req("a", 0, duration=240), _req("b", 330)], Settings(OPUS5))
    assert res.rows[1].cache_read == 0
    assert res.rows[1].cache_event.startswith("EXPIRED")
    one_hour = simulate(
        _prefix(), [_req("a", 0, duration=240), _req("b", 330)], Settings(OPUS5, ttl="1h")
    )
    assert one_hour.rows[1].cache_read == 5100


def test_reads_refresh_the_entry() -> None:
    reqs = [_req("a", 0), _req("b", 240), _req("c", 480)]
    res = simulate(_prefix(), reqs, Settings(OPUS5))
    assert all(r.cache_read > 0 for r in res.rows[1:])


def test_stable_prefix_is_shared_across_conversations() -> None:
    reqs = [_req("a", 0), _req("b", 60, fresh=True)]
    res = simulate(_prefix(), reqs, Settings(OPUS5))
    assert res.rows[1].cache_read == 5000  # system breakpoint only
    tail_only = simulate(_prefix(), reqs, Settings(OPUS5, caching="tail"))
    assert tail_only.rows[1].cache_read == 0


def test_prefix_below_minimum_is_never_cached() -> None:
    haiku = resolve_model("claude-haiku-4-5")  # 4,096 minimum
    res = simulate(_prefix(1000), [_req("a", 0), _req("b", 30)], Settings(haiku))
    assert all(r.cache_write == 0 and r.cache_read == 0 for r in res.rows)
    assert res.rows[0].uncached == 1100


def test_caching_none_bills_everything_as_input() -> None:
    res = simulate(_prefix(), [_req("a", 0), _req("b", 30)], Settings(OPUS5, caching="none"))
    assert [r.uncached for r in res.rows] == [5100, 5400]


def test_prior_thinking_is_carried_only_on_models_that_keep_it() -> None:
    reqs = [_req("a", 0, out=100, thinking=1000), _req("b", 30)]
    keeps = simulate(_prefix(), reqs, Settings(OPUS5)).rows[1]
    strips = simulate(_prefix(), reqs, Settings(resolve_model("claude-sonnet-4-5"))).rows[1]
    assert keeps.total_input - strips.total_input == 1000


def test_settings_reject_impossible_combinations() -> None:
    with pytest.raises(ValueError, match="fast mode"):
        simulate(_prefix(), [_req("a", 0)], Settings(resolve_model("claude-sonnet-5"), fast=True))
    with pytest.raises(ValueError, match="inference_geo"):
        simulate(
            _prefix(), [_req("a", 0)], Settings(resolve_model("claude-haiku-4-5"), geo_us=True)
        )


def test_scenario_gap_and_duration_drive_the_clock(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("x" * 20000)
    spec = {
        "model": "claude-opus-5",
        "tokenizer": "estimate",
        "context": {"claude_md": ["AGENTS.md"]},
        "requests": [
            {"user": "hi", "duration": "1m", "output_tokens": 50},
            {"user": "again", "gap": "10m", "output_tokens": 50},
        ],
    }
    loaded = load(spec, tmp_path)
    assert [r.start for r in loaded.requests] == [0, 660]
    res = simulate(loaded.prefix, loaded.requests, loaded.settings)
    assert res.rows[1].cache_event.startswith("EXPIRED")


def _assistant(
    mid: str, ts: str, *, read: int, w1h: int, out: int, model: str = "claude-opus-5"
) -> str:
    usage = {
        "input_tokens": 3,
        "cache_creation_input_tokens": w1h,
        "cache_read_input_tokens": read,
        "output_tokens": out,
        "output_tokens_details": {"thinking_tokens": out // 2},
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": w1h},
        "server_tool_use": {"web_search_requests": 0},
        "speed": "standard",
        "inference_geo": "not_available",
    }
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": ts,
            "isSidechain": False,
            "message": {"id": mid, "model": model, "usage": usage},
        }
    )


def test_transcript_dedupes_streamed_lines_and_flags_expiry(tmp_path: Path) -> None:
    session = tmp_path / "s1.jsonl"
    session.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "timestamp": "2026-09-01T10:00:00Z"}),
                # One streamed message written as two lines; the later one has final usage.
                _assistant("m1", "2026-09-01T10:00:05Z", read=0, w1h=50000, out=10),
                _assistant("m1", "2026-09-01T10:00:09Z", read=0, w1h=50000, out=400),
                _assistant("m2", "2026-09-01T10:01:00Z", read=50000, w1h=1000, out=300),
                # Two hours idle: the 1h cache is gone and the prefix is re-written.
                _assistant("m3", "2026-09-01T12:01:00Z", read=0, w1h=51500, out=200),
            ]
        )
    )
    sub = tmp_path / "s1" / "subagents"
    sub.mkdir(parents=True)
    (sub / "agent-x.jsonl").write_text(
        _assistant(
            "m9", "2026-09-01T10:00:30Z", read=0, w1h=2000, out=100, model="claude-haiku-4-5"
        )
    )
    res = load_transcript(session)
    assert len(res.rows) == 4
    m1 = next(r for r in res.rows if r.message_id == "m1")
    assert m1.output == 400
    assert m1.cost["total"] == pytest.approx((3 * 5 + 50000 * 10 + 400 * 25) / 1e6)
    m3 = next(r for r in res.rows if r.message_id == "m3")
    assert "expired" in m3.cache_note
    assert m3.miss_penalty == pytest.approx(51000 * 5 * (2.0 - 0.1) / 1e6)
    assert {r.stream for r in res.rows} == {"main", "agent-x"}
    # Mostly 1h writes and few reads: here caching costs MORE than no caching.
    opus_in, opus_out = 50003 + 51003 + 51503, 400 + 300 + 200
    expected = (opus_in * 5 + opus_out * 25 + 2003 * 1 + 100 * 5) / 1e6
    assert res.uncached_equivalent() == pytest.approx(expected)


def test_estimate_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    md = tmp_path / "CLAUDE.md"
    md.write_text("rule\n" * 3000)
    rc = main(
        [
            "estimate",
            "--claude-md",
            str(md),
            "--prompt",
            "do the thing",
            "--output-tokens",
            "500",
            "--prior-gap",
            "2m",
            "--tokenizer",
            "estimate",
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    real = [r for r in data["requests"] if r["counted"]]
    assert len(real) == 1 and real[0]["cache_read"] > 0
    assert data["what_if"]["no caching"] > data["totals"]["total"]


def test_hit_refreshes_shorter_prefix_entries() -> None:
    # A conversation reading its long tail every 4 min keeps the system entry
    # warm, so a new conversation 9 min after the first request still hits it.
    reqs = [_req("a", 0), _req("b", 240), _req("c", 480), _req("d", 540, fresh=True)]
    res = simulate(_prefix(), reqs, Settings(OPUS5))
    assert res.rows[3].cache_read == 5000


def _fallback_line(mid: str, ts: str) -> str:
    usage = {
        "input_tokens": 2,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 77565,
        "output_tokens": 1391,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        "iterations": [
            {
                "input_tokens": 2,
                "output_tokens": 351,
                "cache_read_input_tokens": 80520,
                "cache_creation_input_tokens": 2289,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 0,
                    "ephemeral_1h_input_tokens": 2289,
                },
                "type": "message",
                "model": "claude-fable-5",
            },
            {
                "input_tokens": 2,
                "output_tokens": 1391,
                "cache_read_input_tokens": 77565,
                "cache_creation_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "type": "fallback_message",
                "model": "claude-opus-4-8",
            },
        ],
    }
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": ts,
            "message": {"id": mid, "model": "claude-opus-4-8", "usage": usage},
        }
    )


def test_transcript_prices_each_fallback_attempt_at_its_own_model(tmp_path: Path) -> None:
    session = tmp_path / "s.jsonl"
    session.write_text(_fallback_line("f1", "2026-09-01T10:00:00Z"))
    row = load_transcript(session).rows[0]
    fable = (2 * 10 + 2289 * 20 + 80520 * 1.0 + 351 * 50) / 1e6  # declined mid-stream: billed
    opus48 = (2 * 5 + 77565 * 0.5 + 1391 * 25) / 1e6
    assert row.cost["total"] == pytest.approx(fable + opus48)
    assert row.output == 351 + 1391


def test_transcript_skips_attempt_declined_before_output(tmp_path: Path) -> None:
    line = json.loads(_fallback_line("f2", "2026-09-01T10:00:00Z"))
    line["message"]["usage"]["iterations"][0]["output_tokens"] = 0
    session = tmp_path / "s.jsonl"
    session.write_text(json.dumps(line))
    row = load_transcript(session).rows[0]
    assert row.cost["total"] == pytest.approx((2 * 5 + 77565 * 0.5 + 1391 * 25) / 1e6)


def test_vertex_regional_endpoint_is_ten_percent_more() -> None:
    base = price_usage(OPUS5, uncached=10**6, output=10**6, platform="vertex", endpoint="global")
    us = price_usage(OPUS5, uncached=10**6, output=10**6, platform="vertex", endpoint="us")
    assert base["total"] == pytest.approx(30.0)
    assert us["total"] == pytest.approx(33.0)


def test_vertex_sonnet_45_long_context_reprices_every_token() -> None:
    s45 = resolve_model("claude-sonnet-4-5")
    short = price_usage(s45, read=199_999, output=1000, platform="vertex")
    long = price_usage(s45, read=200_000, output=1000, platform="vertex")
    assert short["output"] == pytest.approx(1000 * 15 / 1e6)
    assert long["output"] == pytest.approx(1000 * 22.5 / 1e6)
    assert long["cache_read"] == pytest.approx(200_000 * 0.6 / 1e6)
    # First-party has no such tier.
    assert price_usage(s45, read=200_000, output=1000)["output"] == pytest.approx(0.015)


def test_vertex_rejects_what_it_does_not_offer() -> None:
    with pytest.raises(ValueError, match="not available on Vertex"):
        simulate(_prefix(), [_req("a", 0)], Settings(OPUS5, fast=True, platform="vertex"))
    with pytest.raises(ValueError, match="not on the Vertex AI price list"):
        simulate(
            _prefix(), [_req("a", 0)], Settings(resolve_model("claude-opus-4-1"), platform="vertex")
        )
    res = simulate(
        _prefix(),
        [_req("a", 0)],
        Settings(resolve_model("claude-opus-4-6"), platform="vertex", endpoint="us"),
    )
    assert any("not listed" in w for w in res.warnings)


def test_vertex_opus_55_global_batch_uses_published_outlier() -> None:
    o55 = resolve_model("claude-opus-5-5")
    glob = price_usage(o55, uncached=10**5, output=10**5, batch=True, platform="vertex")
    us = price_usage(
        o55, uncached=10**5, output=10**5, batch=True, platform="vertex", endpoint="us"
    )
    assert glob["input"] == pytest.approx(0.25) and glob["output"] == pytest.approx(1.25)
    assert us["input"] == pytest.approx(0.22) and us["output"] == pytest.approx(1.10)
    # Batch cache rows follow the 50% rule even on global.
    assert price_usage(o55, read=10**6, batch=True, platform="vertex")[
        "cache_read"
    ] == pytest.approx(0.10)


def test_vertex_warnings_only_when_they_apply() -> None:
    o55 = resolve_model("claude-opus-5-5")
    plain = simulate(_prefix(), [_req("a", 0)], Settings(o55, platform="vertex"))
    assert not plain.warnings
    batched = simulate(_prefix(), [_req("a", 0)], Settings(o55, platform="vertex", batch=True))
    assert any("batch" in w for w in batched.warnings)
    req = _req("a", 0)
    req.web_searches = 2
    searched = simulate(_prefix(), [req], Settings(o55, platform="vertex"))
    assert any("web search" in w for w in searched.warnings)
