"""Model quality ranking, used to decide which results are worth upgrading and with what.

Text stages (summaries, playlist titles, topics) use config.MODEL_RANKING. Transcription uses
config.TRANSCRIBE_RANKING, which can add models (e.g. Codex-served ones) that only translate
audio; pass it as `ranking` wherever transcripts or chunks are compared.
"""

from __future__ import annotations

from . import config

ABSENT = -1  # no result at all
UNRANKED = 0  # a model that isn't in the ranking (or an unknown/legacy record)


def _ranking(ranking: list[str] | None) -> list[str]:
    return config.MODEL_RANKING if ranking is None else ranking


def rank(model: str | None, ranking: list[str] | None = None) -> int:
    """Higher is better. A comma-separated list (a mixed-model transcript) ranks as its worst."""
    if model is None:
        return ABSENT
    parts = [m.strip() for m in model.split(",") if m.strip()]
    if len(parts) > 1:
        return min(rank(m, ranking) for m in parts)
    order = _ranking(ranking)
    return len(order) - order.index(model) if model in order else UNRANKED


def best_rank(ranking: list[str] | None = None) -> int:
    return len(_ranking(ranking))


def better_models(model: str | None, ranking: list[str] | None = None) -> list[str]:
    """Ranked models strictly better than `model`, best first. Empty when nothing would upgrade it."""
    current = rank(model, ranking)
    return [m for m in _ranking(ranking) if rank(m, ranking) > current]


def is_best(model: str | None, ranking: list[str] | None = None) -> bool:
    return rank(model, ranking) >= best_rank(ranking)
