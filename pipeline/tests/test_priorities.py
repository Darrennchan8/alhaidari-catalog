from datetime import UTC, datetime

import pytest

from catalog import cli, config, priorities
from catalog.models import Channel, ChunkInfo, Playlist, Segment, Transcript, VideoStub
from catalog.priorities import Entry

ORDERED = ["a", "b", "c", "d", "e"]
PLAYLISTS = {"PL1": ["d", "b"]}
TOPICS = {"a": ["theology/unity"], "c": ["theology/prophethood"], "e": ["fiqh/purity"]}
TITLES = {"a": ["حوار"], "b": ["Dialogue with Atheists, Episode 2"], "c": [], "d": [], "e": []}


def _rank(entries):
    return priorities.rank(ORDERED, entries, PLAYLISTS, TOPICS, TITLES)


def test_entries_rank_in_file_order_and_keep_their_own_order():
    got = _rank([Entry("playlist", "PL1"), Entry("topic", "theology")])
    assert got == {"d": (0, 0), "b": (0, 1), "a": (1, 0), "c": (1, 1)}


def test_first_matching_entry_wins_and_unknown_videos_are_ignored():
    got = _rank([Entry("video", "c"), Entry("topic", "theology/prophethood"), Entry("video", "zz")])
    assert got == {"c": (0, 0)}


def test_search_matches_any_title_case_insensitively():
    assert _rank([Entry("search", "atheists")]) == {"b": (0, 0)}
    assert _rank([Entry("search", "حوار")]) == {"a": (0, 0)}


def test_unknown_playlist_is_an_error():
    with pytest.raises(ValueError, match="unknown playlist"):
        _rank([Entry("playlist", "nope")])


def test_load_validates_entries(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("priorities:\n  - playlist: PL1\n  - search: Episode 1\n")
    assert priorities.load(f) == [Entry("playlist", "PL1"), Entry("search", "Episode 1")]
    f.write_text("priorities:\n  - series: x\n")
    with pytest.raises(ValueError, match="unknown kind"):
        priorities.load(f)
    f.write_text("priorities: []\n")
    assert priorities.load(f) == []


def _transcript(vid: str, model: str, problem: str | None = None) -> Transcript:
    now = datetime.now(UTC)
    info = ChunkInfo(start=0, end=60, model=model, translated_at=now, problem=problem)
    seg = Segment(start=0, end=60, text="x")
    return Transcript(
        id=vid,
        model=model,
        created_at=now,
        duration=60,
        chunks=1,
        chunk_info=[info],
        segments=[seg],
    )


def test_queue_tiers(tmp_path, monkeypatch, ranking):
    f = tmp_path / "priorities.yaml"
    f.write_text("priorities:\n  - playlist: PL1\n")
    monkeypatch.setattr(config, "PRIORITIES_FILE", f)
    monkeypatch.setattr(config, "ASSIGNMENTS_FILE", tmp_path / "none.json")
    ch = Channel(
        url="u",
        synced_at=datetime.now(UTC),
        videos=[VideoStub(id=v, title_ar=v) for v in ORDERED],
        playlists=[Playlist(id="PL1", title_ar="pl", video_ids=["d", "b"])],
    )
    existing = {
        "a": _transcript("a", "lite"),  # plain upgrade
        "b": _transcript("b", "lite"),  # prioritized upgrade
        "c": _transcript("c", "lite", problem="covers only 10s"),  # failed chunk
        "e": _transcript("e", "best"),  # nothing to do
    }
    jobs = cli._transcription_queue(ch, existing, ORDERED, ranking)
    assert [(j.vid, j.tier) for j in jobs] == [
        ("c", "with failed chunks"),
        ("d", "prioritized"),  # new before upgrade within the entry
        ("b", "prioritized"),
        ("a", "upgradable"),
    ]
    assert jobs[1].entry == "playlist: PL1"
    assert jobs[1].eligible("lite") and not jobs[2].eligible("lite") and jobs[2].eligible("ok")
