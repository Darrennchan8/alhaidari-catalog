import json
import subprocess
from pathlib import Path

import pytest
from google.genai import types
from pydantic import BaseModel

from catalog import codex, config, quality
from catalog.codex import Codex, parse_answer, strict_schema
from catalog.gemini import Gemini, QuotaExhausted
from catalog.transcribe import _ChunkOut

NOW = 1_800_000_000.0
ASTRA = "astra"


class Out(BaseModel):
    text: str


def _limits(primary: float, secondary: float) -> dict:
    return {
        "limit_id": "codex",
        "primary": {"used_percent": primary, "window_minutes": 300, "resets_at": NOW + 3600},
        "secondary": {"used_percent": secondary, "window_minutes": 10080, "resets_at": NOW + 86400},
    }


class FakeCodexCLI:
    """Stands in for `codex exec`: writes the answer and a rollout file with a usage reading."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.answers: list = []  # per call: (answer text or None, rate limits, error or None)
        self.calls: list[dict] = []
        self.deleted: list[str] = []
        self.delete_fails = False

    def __call__(self, cmd, input=None, cwd=None, **kw):
        if cmd[1] == "delete":
            assert cmd[:3] == [config.CODEX_BIN, "delete", "--force"]
            self.deleted.append(cmd[3])
            return subprocess.CompletedProcess(cmd, int(self.delete_fails), "", "no such session")
        self.calls.append(
            {"cmd": cmd, "prompt": input, "files": sorted(p.name for p in cwd.iterdir())}
        )
        answer, limits, error = self.answers.pop(0)
        thread = f"thread-{len(self.calls)}"
        day = self.home / "sessions" / "2026" / "12" / "18"
        day.mkdir(parents=True, exist_ok=True)
        event = {"type": "event_msg", "payload": {"type": "token_count", "rate_limits": limits}}
        (day / f"rollout-2026-12-18T00-00-00-{thread}.jsonl").write_text(json.dumps(event) + "\n")
        events = [{"type": "thread.started", "thread_id": thread}]
        if error == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1, output=json.dumps(events[0]).encode())
        if error:
            events.append({"type": "turn.failed", "error": {"message": error}})
        else:
            Path(cmd[cmd.index("-o") + 1]).write_text(answer)
            events.append({"type": "turn.completed", "usage": {"input_tokens": 1}})
        stdout = "\n".join(json.dumps(e) for e in events)
        return subprocess.CompletedProcess(cmd, 1 if error else 0, stdout, "")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CODEX_HOME", tmp_path / "codex-home")
    monkeypatch.setattr(config, "CODEX_MODELS", [ASTRA])
    monkeypatch.setattr(config, "GEMINI_MIN_INTERVAL", 0)
    monkeypatch.setattr(codex, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(codex.audio, "probe_duration", lambda p: 720.0)
    monkeypatch.setattr(codex, "_to_mp4", lambda src, dest, length: dest.write_bytes(b"mp4"))
    return FakeCodexCLI(tmp_path / "codex-home")


def _gem(cli) -> Gemini:
    clock = lambda: NOW  # noqa: E731
    return Gemini(api_key="", clock=clock, sleep=lambda s: None, codex=Codex(run=cli, clock=clock))


CONTENTS = [types.Part.from_bytes(data=b"ogg", mime_type="audio/ogg"), "Translate part 1 of 5."]


def test_strict_schema_inlines_refs_and_requires_everything():
    s = strict_schema(_ChunkOut)
    seg = s["properties"]["segments"]["items"]
    assert "$defs" not in s and "$ref" not in json.dumps(s)
    assert s["additionalProperties"] is False and seg["additionalProperties"] is False
    assert set(seg["required"]) == {"start", "end", "speaker", "kind", "text", "terms"}


def test_parse_answer_accepts_fenced_json():
    assert parse_answer('```json\n{"text": "hi"}\n```', Out).text == "hi"


def test_codex_call_returns_result_and_records_usage(cli):
    cli.answers.append(('{"text": "hello"}', _limits(10, 5), None))
    gem = _gem(cli)
    assert gem.generate([ASTRA], CONTENTS, Out, system="You translate.").text == "hello"
    assert gem.last_model == ASTRA
    call = cli.calls[0]
    assert call["cmd"][:4] == [config.CODEX_BIN, "exec", "-m", ASTRA]
    assert "clip.mp4" in call["files"] and "schema.json" in call["files"]
    assert call["prompt"].startswith("You translate.") and "clip.mp4" in call["prompt"]
    assert gem.codex.limits()["rate_limits"]["primary"]["used_percent"] == 10
    assert gem.available([ASTRA]) == [ASTRA]
    assert cli.deleted == ["thread-1"]
    assert not list(config.CODEX_HOME.glob("sessions/*/*/*/rollout-*.jsonl"))  # cleaned up


def test_failed_delete_still_returns_the_answer_and_removes_the_rollout(cli):
    cli.answers.append(('{"text": "hello"}', _limits(10, 5), None))
    cli.delete_fails = True
    assert _gem(cli).generate([ASTRA], CONTENTS, Out).text == "hello"
    assert not list(config.CODEX_HOME.glob("sessions/*/*/*/rollout-*.jsonl"))


def test_timed_out_session_is_deleted_too(cli):
    cli.answers += [(None, _limits(1, 1), "timeout"), (None, _limits(1, 1), "timeout")]
    with pytest.raises(RuntimeError, match="Codex call failed 2 times"):
        _gem(cli).generate([ASTRA], CONTENTS, Out)
    assert cli.deleted == ["thread-1", "thread-2"]
    assert not list(config.CODEX_HOME.glob("sessions/*/*/*/rollout-*.jsonl"))


# In _limits(), the 5-hour window started 4 h ago (cap now 80% of the ceiling) and the weekly
# window 6 days ago (cap now 6/7 of the ceiling). Default ceilings: 95% / 95%.
FIVE_H_START = NOW + 3600 - 300 * 60


def test_window_cap_ramps_linearly_from_zero_to_the_ceiling():
    w = {"window_minutes": 300, "resets_at": NOW + 150 * 60}  # half-way through the window
    assert codex.window_cap({**w, "used_percent": 0}, 95, NOW) == (47.5, 0.0)
    assert codex.window_cap({**w, "used_percent": 40}, 95, NOW) == (47.5, 0.0)
    cap, until = codex.window_cap({**w, "used_percent": 60}, 95, NOW)
    assert cap == 47.5 and until == pytest.approx(NOW - 150 * 60 + 60 / 95 * 300 * 60)
    # At or past the ceiling: wait for the reset. A window that already reset: no wait.
    assert codex.window_cap({**w, "used_percent": 95}, 95, NOW)[1] == NOW + 150 * 60
    assert codex.window_cap({**w, "used_percent": 99, "resets_at": NOW - 1}, 95, NOW)[1] == 0


def test_usage_above_the_ramp_pauses_codex_until_the_cap_catches_up(cli):
    cli.answers.append(('{"text": "hello"}', _limits(80, 10), None))  # 5-hour cap is now 76%
    gem = _gem(cli)
    assert gem.generate([ASTRA], CONTENTS, Out).text == "hello"  # this result is kept
    assert gem.available([ASTRA]) == []
    assert gem.codex.blocked_until() == pytest.approx(FIVE_H_START + 80 / 95 * 300 * 60)
    # A new run (new client) starts paused too, without calling Codex.
    gem2 = _gem(cli)
    assert gem2.available([ASTRA]) == []
    with pytest.raises(QuotaExhausted):
        gem2.generate([ASTRA], CONTENTS, Out)
    assert len(cli.calls) == 1


@pytest.mark.parametrize(("primary", "secondary", "until"), [(95, 10, 3600), (10, 95, 86400)])
def test_reaching_a_ceiling_pauses_codex_until_that_window_resets(cli, primary, secondary, until):
    cli.answers.append(('{"text": "hello"}', _limits(primary, secondary), None))
    gem = _gem(cli)
    gem.generate([ASTRA], CONTENTS, Out)
    assert gem.available([ASTRA]) == [] and gem.codex.blocked_until() == NOW + until


def test_below_the_caps_codex_stays_available(cli):
    cli.answers.append(('{"text": "hello"}', _limits(76, 81), None))
    gem = _gem(cli)
    gem.generate([ASTRA], CONTENTS, Out)
    assert gem.available([ASTRA]) == [ASTRA] and gem.codex.blocked_until() == 0


def test_flat_ceilings_without_the_ramp(cli, monkeypatch):
    monkeypatch.setattr(config, "CODEX_RAMP", False)
    monkeypatch.setattr(config, "CODEX_MAX_5H", 85)
    monkeypatch.setattr(config, "CODEX_MAX_WEEK", 90)
    cli.answers += [
        ('{"text": "a"}', _limits(84, 89), None),
        ('{"text": "b"}', _limits(85, 10), None),
    ]
    gem = _gem(cli)
    gem.generate([ASTRA], CONTENTS, Out)
    assert gem.codex.blocked_until() == 0
    gem.generate([ASTRA], CONTENTS, Out)
    assert gem.codex.blocked_until() == NOW + 3600


def test_usage_limit_error_marks_codex_exhausted(cli):
    cli.answers.append((None, _limits(100, 40), "You've hit your usage limit. Try again later."))
    gem = _gem(cli)
    with pytest.raises(QuotaExhausted):
        gem.generate([ASTRA], CONTENTS, Out)
    assert gem.codex.blocked_until() == NOW + 3600


def test_bad_answer_is_retried_once_then_fails(cli):
    cli.answers += [("not json", _limits(1, 1), None), ("still not json", _limits(2, 1), None)]
    gem = _gem(cli)
    with pytest.raises(RuntimeError, match="Codex call failed 2 times"):
        gem.generate([ASTRA], CONTENTS, Out)
    assert len(cli.calls) == 2


def test_codex_models_rank_only_for_transcription(monkeypatch):
    monkeypatch.setattr(config, "CODEX_MODELS", [ASTRA])
    monkeypatch.setattr(config, "TRANSCRIBE_RANKING", [ASTRA, *config.MODEL_RANKING])
    # Summaries and topics by the best Gemini model are not upgraded by a Codex model...
    assert quality.is_best("best")
    assert quality.better_models("best") == []
    # ...but transcripts are.
    assert quality.better_models("best", config.TRANSCRIBE_RANKING) == [ASTRA]
    assert quality.is_best(ASTRA, config.TRANSCRIBE_RANKING)
