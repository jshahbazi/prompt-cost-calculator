"""CLI coverage for incomplete reports and newly supported model pricing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_cost.cli import main


def _assistant(model: str, mid: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "timestamp": "2026-09-30T10:00:00Z",
            "message": {
                "id": mid,
                "model": model,
                "usage": {"input_tokens": 1000, "output_tokens": 200},
            },
        }
    )


@pytest.mark.parametrize("json_output", [False, True])
def test_unpriced_transcript_has_nonzero_exit_and_visible_incomplete_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    json_output: bool,
) -> None:
    session = tmp_path / "unknown.jsonl"
    session.write_text(_assistant("claude-future-unpriced", "a"))
    args = ["transcript", str(session)] + (["--json"] if json_output else [])
    assert main(args) == 2
    output = capsys.readouterr().out
    if json_output:
        data = json.loads(output)
        assert data["complete"] is False
        assert data["status"] == "incomplete"
        assert data["skipped"] == {"claude-future-unpriced": 1}
        assert data["warnings"]
    else:
        assert "INCOMPLETE" in output
        assert "claude-future-unpriced" in output
        assert "No billable assistant messages found" not in output


def test_partial_transcript_keeps_priced_total_and_nonzero_exit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = tmp_path / "partial.jsonl"
    session.write_text(
        "\n".join(
            [
                _assistant("claude-opus-5", "known"),
                _assistant("claude-future-unpriced", "unknown"),
            ]
        )
    )
    assert main(["transcript", str(session), "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["complete"] is False
    assert len(data["requests"]) == 1
    assert data["totals"]["total"] == pytest.approx(0.01)


def test_sonnet_55_transcript_is_priced_and_complete(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = tmp_path / "sonnet.jsonl"
    session.write_text(_assistant("claude-sonnet-5-5", "a"))
    assert main(["transcript", str(session), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["complete"] is True
    assert data["status"] == "complete"
    assert data["skipped"] == {}
    assert data["totals"]["total"] == pytest.approx(0.004)
