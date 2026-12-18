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
