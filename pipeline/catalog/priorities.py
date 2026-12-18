"""Transcription priorities from priorities.yaml: which videos to translate first.

Each entry selects videos; earlier entries come first. A video selected by several entries
takes its earliest. Within an entry, videos keep the run's --order (a playlist keeps its own
episode order). Everything not selected comes after all entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from . import config

KINDS = ("video", "playlist", "topic", "search")


@dataclass(frozen=True)
class Entry:
    kind: str
    value: str

    def label(self) -> str:
        return f"{self.kind}: {self.value}"


def load(path: Path | None = None) -> list[Entry]:
    path = path or config.PRIORITIES_FILE
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries: list[Entry] = []
    for i, item in enumerate(raw.get("priorities") or [], 1):
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(
                f"{path.name} entry {i}: expected one 'kind: value' pair, got {item!r}"
            )
        ((kind, value),) = item.items()
        if kind not in KINDS:
            raise ValueError(
                f"{path.name} entry {i}: unknown kind {kind!r} (use {', '.join(KINDS)})"
            )
        entries.append(Entry(kind, str(value).strip()))
    return entries


def rank(
    ordered: list[str],
    entries: list[Entry],
    playlists: dict[str, list[str]],
    topics: dict[str, list[str]],
    titles: dict[str, list[str]],
) -> dict[str, tuple[int, int]]:
    """Map each selected video to (entry index, position within the entry).

    `ordered` is the run's --order; `playlists` maps playlist id -> video ids in episode order;
    `topics` maps video id -> assigned "category/subtopic" keys; `titles` maps video id -> its
    titles (Arabic, English) for `search` entries."""
    known = set(ordered)
    out: dict[str, tuple[int, int]] = {}
    for i, e in enumerate(entries):
        if e.kind == "video":
            picked = [e.value]
        elif e.kind == "playlist":
            if e.value not in playlists:
                raise ValueError(f"priorities: unknown playlist {e.value}")
            picked = playlists[e.value]
        elif e.kind == "topic":
            key = e.value.strip("/")
            picked = [
                v
                for v in ordered
                if any(t == key or t.startswith(key + "/") for t in topics.get(v, []))
            ]
        else:  # search
            needle = e.value.casefold()
            picked = [v for v in ordered if any(needle in t.casefold() for t in titles.get(v, []))]
        for pos, vid in enumerate(picked):
            if vid in known and vid not in out:
                out[vid] = (i, pos)
    return out
