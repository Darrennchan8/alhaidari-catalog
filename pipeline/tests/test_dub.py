import array
import itertools

import pytest

from catalog import dub
from catalog.dub import (
    DUCK,
    LEVEL_RATE,
    MAX_TEMPO,
    PHRASE_GAP,
    duck_gain,
    plan_phrases,
    plan_pieces,
    split_phrases,
)


def test_phrases_on_time_play_at_arrival_minus_latency_unchanged():
    plan = plan_phrases([(3.0, 2.0), (6.0, 1.5)], latency=2.0)
    assert plan == [(1.0, 1.0), (4.0, 1.0)]
    assert plan_phrases([(0.5, 1.0)], latency=2.0) == [(0.0, 1.0)]  # never before the start


def test_late_phrases_are_sped_up_to_catch_up_within_limits():
    # Second phrase belongs at 2.0 s but the first (10 s long) runs until 11 s.
    plan = plan_phrases([(3.0, 10.0), (4.0, 10.0), (30.0, 2.0)], latency=2.0)
    (s1, t1), (s2, t2), (s3, t3) = plan
    assert (s1, t1) == (1.0, 1.0)
    assert s2 == pytest.approx(11.0 + PHRASE_GAP)  # no overlap
    assert 1.0 < t2 <= MAX_TEMPO
    end2 = s2 + 10.0 / t2
    assert end2 < 11.0 + PHRASE_GAP + 10.0  # it caught up some of the lag
    assert (s3, t3) == (28.0, 1.0)  # back on time later


def test_split_phrases_drops_silent_chunks_between_phrases():
    loud = array.array("h", [3000, -3000] * 100).tobytes()
    silent = bytes(400)
    chunks = [(1.0, loud), (1.1, loud), (1.2, silent), (1.3, silent), (2.0, loud)]
    phrases = split_phrases(chunks)
    assert [at for at, _ in phrases] == [1.0, 2.0]
    assert len(phrases[0][1]) == 2 * len(loud)


def test_duck_gain_ducks_speech_with_ramps_and_bridges_short_pauses():
    loud, quiet = 0.1, 0.0
    second = LEVEL_RATE
    # 2 s quiet, 1 s speech, 0.5 s pause (bridged), 1 s speech, 3 s quiet
    levels = (
        [quiet] * 2 * second
        + [loud] * second
        + [quiet] * (second // 2)
        + [loud] * second
        + [quiet] * 3 * second
    )
    g = duck_gain(levels)
    assert g[0] == 1.0 and g[-1] == 1.0  # untouched far from speech
    assert g[2 * second + 10] == pytest.approx(DUCK)  # ducked during speech
    assert g[3 * second + 25] == pytest.approx(DUCK)  # ...and through the short pause
    assert DUCK < g[2 * second - 10] < 1.0  # fading down just before speech starts
    after = 2 * second + second + second // 2 + second
    assert DUCK < g[after + 20] < 1.0  # fading back up after
    assert g[after + second] == 1.0


def test_duck_gain_keeps_music_and_silence_untouched():
    assert duck_gain([0.004] * 300) == [1.0] * 300  # below the speech level


def test_pieces_stay_under_the_session_limit():
    for duration in (300, 2400, 3000, 7200, 3 * 3600 + 1234):
        pieces = plan_pieces(duration, silences=[])
        assert pieces[0].start == 0 and pieces[-1].end == duration
        assert all(p.end - p.start <= 50 * 60 for p in pieces)
        assert all(a.end == b.start for a, b in itertools.pairwise(pieces))


def test_system_instruction_carries_the_glossary():
    text = dub.system_instruction()
    assert "al-Haydari" in text and "ijtihad" in text


def test_upload_moves_dubs_to_the_remote_with_readable_names(tmp_path, monkeypatch):
    import json
    import os

    from catalog import config

    monkeypatch.setattr(dub, "DUB_DIR", tmp_path / "dubs")
    monkeypatch.setattr(config, "ENRICH_DIR", tmp_path / "enrich")
    monkeypatch.setattr(dub, "REMOTE", "fake:Dubs")
    (tmp_path / "dubs").mkdir()
    (tmp_path / "enrich").mkdir()
    (tmp_path / "enrich" / "abc.json").write_text(
        json.dumps(
            {
                "id": "abc",
                "model": "m",
                "created_at": "2026-01-01T00:00:00Z",
                "source": "transcript",
                "title_en": 'What is "Being"? Part 1/2',
                "series_en": "Dialogue with Atheists",
            }
        )
    )
    (tmp_path / "dubs" / "abc.m4a").write_bytes(b"audio")
    (tmp_path / "dubs" / "abc.json").write_text("{}")
    # A stand-in rclone that "uploads" by moving the file into a folder.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote = tmp_path / "remote"
    (bin_dir / "rclone").write_text(
        f'#!/bin/sh\nmkdir -p "{remote}"\nmv "$2" "{remote}/$(echo "$3" | tr / _)"\n'
    )
    (bin_dir / "rclone").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    assert dub.upload_pending() == 1
    assert not (tmp_path / "dubs" / "abc.m4a").exists()
    dest = "fake:Dubs/Dialogue with Atheists/What is Being Part 1 2 [abc].m4a"
    assert json.loads((tmp_path / "dubs" / "abc.json").read_text())["remote"] == dest
    assert dub.is_dubbed("abc") and not dub.is_dubbed("other")


def test_dub_many_stops_after_consecutive_download_failures(tmp_path, monkeypatch):
    import asyncio

    from catalog import ytdlp

    monkeypatch.setattr(dub, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(dub, "DUB_DIR", tmp_path / "dubs")
    monkeypatch.setattr(dub, "REMOTE", "")
    monkeypatch.setattr(dub.config, "RAW", tmp_path)
    monkeypatch.setattr(dub, "MIN_FREE_GB", 0.0)
    calls: list[str] = []

    async def fail_download(client, vid):
        calls.append(vid)
        raise ytdlp.YtDlpError("Sign in to confirm you're not a bot")

    monkeypatch.setattr(dub, "dub_video", fail_download)
    done = asyncio.run(
        dub.dub_many(
            [f"v{i}" for i in range(10)], workers=1, make_client=lambda: object()
        )
    )
    assert done == 0
    assert len(calls) == dub.MAX_CONSECUTIVE_DOWNLOAD_FAILURES


def test_find_cached_audio_reuses_audio_dir(tmp_path, monkeypatch):
    from catalog import config

    monkeypatch.setattr(config, "AUDIO_DIR", tmp_path)
    (tmp_path / "vid1.m4a.part").write_bytes(b"partial")
    assert dub._find_cached_audio("vid1") is None
    (tmp_path / "vid1.m4a").write_bytes(b"audio")
    assert dub._find_cached_audio("vid1") == tmp_path / "vid1.m4a"
