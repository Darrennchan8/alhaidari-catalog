import json
import subprocess
from pathlib import Path

import pytest
from google.genai import types
from pydantic import BaseModel

from catalog import codex, config, gemini, quality
from catalog.codex import (
    Codex,
    LiveStatus,
    normalize_rate_limits,
    parse_answer,
    primary_cap,
    read_rate_limits,
    strict_schema,
    weekly_cap,
)
from catalog.gemini import Gemini, QuotaExhausted
from catalog.transcribe import _ChunkOut

NOW = 1_800_000_000.0
HOUR = 3600.0
ASTRA = "astra"


class Out(BaseModel):
    text: str


def _limits(
    primary: float,
    secondary: float,
    *,
    p_left_h: float = 1.0,
    w_left_h: float = 24.0,
) -> dict:
    return {
        "limit_id": "codex",
        "primary": {
            "used_percent": primary,
            "window_minutes": 300,
            "resets_at": NOW + p_left_h * HOUR,
        },
        "secondary": {
            "used_percent": secondary,
            "window_minutes": 10080,
            "resets_at": NOW + w_left_h * HOUR,
        },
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


def _gem(cli, *, clock=None, probe=None) -> Gemini:
    clk = clock or (lambda: NOW)
    prb = probe if probe is not None else (lambda: None)
    return Gemini(
        api_key="",
        clock=clk,
        sleep=lambda s: None,
        codex=Codex(run=cli, clock=clk, probe=prb),
    )


CONTENTS = [types.Part.from_bytes(data=b"ogg", mime_type="audio/ogg"), "Translate part 1 of 5."]


def test_strict_schema_inlines_refs_and_requires_everything():
    s = strict_schema(_ChunkOut)
    seg = s["properties"]["segments"]["items"]
    assert "$defs" not in s and "$ref" not in json.dumps(s)
    assert s["additionalProperties"] is False and seg["additionalProperties"] is False
    assert set(seg["required"]) == {"start", "end", "speaker", "kind", "text", "terms"}


def test_parse_answer_accepts_fenced_json():
    assert parse_answer('```json\n{"text": "hi"}\n```', Out).text == "hi"


def test_normalize_rate_limits_selects_codex_and_ignores_premium(tmp_path):
    rpc_payload = {
        "rateLimits": {"limitId": "premium", "primary": None, "secondary": None},
        "rateLimitsByLimitId": {
            "codex": {
                "limitId": "codex",
                "primary": {"usedPercent": 42, "windowDurationMins": 300, "resetsAt": 1234},
                "secondary": {"usedPercent": 15, "windowDurationMins": 10080, "resetsAt": 5678},
                "planType": "plus",
            }
        },
    }
    norm = normalize_rate_limits(rpc_payload)
    assert norm is not None
    assert norm["primary"] == {"used_percent": 42.0, "window_minutes": 300, "resets_at": 1234.0}
    assert norm["secondary"] == {"used_percent": 15.0, "window_minutes": 10080, "resets_at": 5678.0}
    assert normalize_rate_limits({"limit_id": "premium", "primary": None}) is None

    # Rollout with a trailing `premium` event still returns the last `codex` event.
    day = tmp_path / "sessions" / "2027" / "01" / "01"
    day.mkdir(parents=True)
    rollout = day / "rollout-2027-01-01T00-00-00-abc.jsonl"
    rollout.write_text(
        "\n".join(
            [
                json.dumps({"payload": {"rate_limits": _limits(55, 22)}}),
                json.dumps({"payload": {"rate_limits": {"limit_id": "premium", "primary": None}}}),
            ]
        )
        + "\n"
    )
    rl = read_rate_limits("abc", home=tmp_path)
    assert rl is not None and rl["primary"]["used_percent"] == 55.0


def test_codex_call_returns_result_and_records_usage(cli):
    # w_left_h=24 -> weekly cap = 95 - 48 = 47%, so secondary=5% stays available.
    cli.answers.append(('{"text": "hello"}', _limits(10, 5, w_left_h=24), None))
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


# ---- quota policy: back-loaded weekly + flat 5-hour ------------------------------------------


def test_weekly_cap_backloads_until_endgame():
    # Defaults: ceiling=95%, rate=2.0%/h -> burn starts at 47.5h before reset.
    # Early in week (100h left): cap is 0%, blocked even at 0% used until 47.5h before reset.
    w_early = {"window_minutes": 10080, "resets_at": NOW + 100 * HOUR}
    cap, until = weekly_cap({**w_early, "used_percent": 0}, NOW)
    assert cap == 0.0 and until == pytest.approx(NOW + (100 - 47.5) * HOUR)

    # 40h left: cap = 95 - 80 = 15%. 10% used is allowed; 30% waits until 32.5h left (+7.5h).
    w_mid = {"window_minutes": 10080, "resets_at": NOW + 40 * HOUR}
    assert weekly_cap({**w_mid, "used_percent": 10}, NOW) == (15.0, 0.0)
    cap, until = weekly_cap({**w_mid, "used_percent": 30}, NOW)
    assert cap == 15.0 and until == pytest.approx(NOW + 7.5 * HOUR)

    # 30h left, 30% used: cap = 35% -> allowed.
    w_burn = {"window_minutes": 10080, "resets_at": NOW + 30 * HOUR}
    assert weekly_cap({**w_burn, "used_percent": 30}, NOW) == (35.0, 0.0)

    # At ceiling (95%): wait for reset.
    assert weekly_cap({**w_burn, "used_percent": 95}, NOW)[1] == NOW + 30 * HOUR

    # Fresh / expired weekly window: allowed immediately so 1 chunk starts the clock.
    assert weekly_cap({"used_percent": 0, "resets_at": None}, NOW) == (95.0, 0.0)
    assert weekly_cap({"used_percent": 99, "resets_at": NOW - 1}, NOW) == (95.0, 0.0)


def test_primary_cap_is_flat_and_rises_in_final_hours():
    p = {"window_minutes": 300, "resets_at": NOW + 2 * HOUR}
    sec_normal = {"window_minutes": 10080, "resets_at": NOW + 24 * HOUR}
    sec_final = {"window_minutes": 10080, "resets_at": NOW + 5 * HOUR}

    # Normal: flat 80% ceiling.
    assert primary_cap({**p, "used_percent": 79}, sec_normal, NOW) == (80.0, 0.0)
    assert primary_cap({**p, "used_percent": 80}, sec_normal, NOW) == (80.0, NOW + 2 * HOUR)

    # Final 6 hours before weekly reset: ceiling rises to 95%.
    assert primary_cap({**p, "used_percent": 85}, sec_final, NOW) == (95.0, 0.0)
    assert primary_cap({**p, "used_percent": 95}, sec_final, NOW) == (95.0, NOW + 2 * HOUR)

    # Expired 5h window: allowed.
    assert primary_cap({"used_percent": 100, "resets_at": NOW - 1}, sec_normal, NOW) == (80.0, 0.0)


def test_fresh_window_starts_with_one_chunk_then_pauses_until_endgame(cli):
    # No reading yet -> fresh window allowed; chunk starts a 7-day window even if weekly reads 0%.
    cli.answers.append(('{"text": "hello"}', _limits(2, 0, p_left_h=5, w_left_h=168), None))
    gem = _gem(cli)
    assert gem.generate([ASTRA], CONTENTS, Out).text == "hello"
    assert gem.available([ASTRA]) == []
    assert gem.codex.blocked_until() == pytest.approx(NOW + (168 - 47.5) * HOUR)

    # A new client also stays paused without calling Codex (fallback to saved limits).
    gem2 = _gem(cli)
    assert gem2.available([ASTRA]) == []
    with pytest.raises(QuotaExhausted):
        gem2.generate([ASTRA], CONTENTS, Out)
    assert len(cli.calls) == 1


def test_codex_pauses_are_not_persisted_to_quota_json_and_early_reset_recovers(cli):
    # First run hits weekly back-load pause (120h left, 30% used -> paused for 87.5h).
    cli.answers.append(('{"text": "a"}', _limits(10, 30, w_left_h=120), None))
    gem1 = _gem(cli)
    gem1.generate([ASTRA], CONTENTS, Out)
    assert gem1.available([ASTRA]) == []
    # quota.json must NOT persist the Codex pause.
    assert not gemini.QUOTA_FILE.exists() or ASTRA not in json.loads(gemini.QUOTA_FILE.read_text())

    # Also simulate a prior limit_hit_until, then OpenAI resets the weekly window early!
    gem1.codex.record_limit_hit(NOW + 120 * HOUR)
    early_reset = LiveStatus(
        rate_limits=_limits(0, 0, p_left_h=0, w_left_h=-1),  # expired/reset window
        active_threads=0,
        ordinary_usage_allowed=True,
    )
    cli.answers.append(('{"text": "b"}', _limits(3, 1, w_left_h=24), None))
    gem2 = _gem(cli, probe=lambda: early_reset)
    assert gem2.available([ASTRA]) == [ASTRA]
    assert gem2.generate([ASTRA], CONTENTS, Out).text == "b"
    assert len(cli.calls) == 2


def test_burn_override_ignores_weekly_backload(cli):
    # 120h left, 10% used: normally blocked by back-load, allowed with burn_until.
    cli.answers.append(('{"text": "a"}', _limits(10, 10, w_left_h=120), None))
    gem = _gem(cli)
    gem.generate([ASTRA], CONTENTS, Out)
    assert gem.codex.blocked_until() > NOW

    gem.codex.set_burn_until(NOW + 12 * HOUR)
    assert gem.codex.blocked_until() == 0.0
    # 5-hour cap still enforced during burn mode!
    gem.codex.record_reading(_limits(80, 10, p_left_h=3, w_left_h=120))
    assert gem.codex.blocked_until() == NOW + 3 * HOUR
    gem.codex.set_burn_until(None)


def test_failed_live_read_falls_back_to_saved_limits(cli):
    cli.answers.append(('{"text": "a"}', _limits(80, 10, p_left_h=2, w_left_h=24), None))
    gem1 = _gem(cli, probe=lambda: None)
    gem1.generate([ASTRA], CONTENTS, Out)

    gem2 = _gem(cli, probe=lambda: None)
    assert gem2.codex.blocked_until() == NOW + 2 * HOUR
    assert gem2.available([ASTRA]) == []


def test_external_usage_triggers_cooldown_but_is_dropped_in_final_hours(cli):
    t = [NOW]
    clk = lambda: t[0]  # noqa: E731

    # Seed a saved reading in the endgame (20h left -> cap 55%).
    c = Codex(run=cli, clock=clk, probe=lambda: None)
    c.record_reading(_limits(10, 20, p_left_h=3, w_left_h=20))

    # 1% rise is within lag tolerance -> does NOT trigger cooldown.
    t[0] += 60
    c._probe = lambda: LiveStatus(rate_limits=_limits(11, 20, p_left_h=3, w_left_h=20))
    assert c.blocked_until() == 0.0

    # +5% rise from another device -> triggers 30-min user cooldown!
    t[0] += 60
    c._probe = lambda: LiveStatus(rate_limits=_limits(16, 21, p_left_h=3, w_left_h=20))
    assert c.blocked_until() == pytest.approx(t[0] + config.CODEX_USER_COOLDOWN)
    assert c.pause_reason() == "user active"

    # Once 30 min passes with no further rise, cooldown clears.
    t[0] += config.CODEX_USER_COOLDOWN + 1
    assert c.blocked_until() == 0.0

    # In the final 6 hours before weekly reset, user cooldown is dropped...
    t[0] = NOW + 15 * HOUR  # 5h before w_left_h=20 reset
    c._probe = lambda: LiveStatus(rate_limits=_limits(25, 22, p_left_h=18, w_left_h=20))
    assert c.blocked_until() == 0.0

    # ...but an actively running local Codex thread STILL yields even in the final 6 hours!
    t[0] += 60
    c._probe = lambda: LiveStatus(
        rate_limits=_limits(25, 22, p_left_h=18, w_left_h=20), active_threads=1
    )
    assert c.blocked_until() == pytest.approx(t[0] + codex.ACTIVE_THREAD_WAIT)
    assert c.pause_reason() == "active Codex session"


def test_usage_limit_error_marks_codex_exhausted(cli):
    cli.answers.append((None, _limits(100, 40), "You've hit your usage limit. Try again later."))
    gem = _gem(cli)
    with pytest.raises(QuotaExhausted):
        gem.generate([ASTRA], CONTENTS, Out)
    assert gem.codex.blocked_until() == NOW + 1 * HOUR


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
