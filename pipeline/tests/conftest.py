import pytest

from catalog import config

RANKING = ["best", "good", "ok", "lite"]


@pytest.fixture(autouse=True)
def ranking(monkeypatch):
    """A fixed model ranking for every test, independent of env configuration."""
    monkeypatch.setattr(config, "MODEL_RANKING", list(RANKING))
    monkeypatch.setattr(config, "TRANSCRIBE_RANKING", list(RANKING))
    monkeypatch.setattr(config, "CODEX_MODELS", [])
    return RANKING


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch):
    """Keep tests from appending to the real attempt log or review decisions."""
    monkeypatch.setattr(config, "ATTEMPTS_FILE", tmp_path / "attempts.jsonl")
    monkeypatch.setattr(config, "REVIEW_FILE", tmp_path / "review.json")
    from catalog import gemini

    monkeypatch.setattr(gemini, "REQUESTS_FILE", tmp_path / "requests.jsonl")
    monkeypatch.setattr(gemini, "QUOTA_FILE", tmp_path / "quota.json")
    from catalog import codex

    monkeypatch.setattr(codex, "LIMITS_FILE", tmp_path / "codex_limits.json")
    monkeypatch.setattr(codex, "read_live_status", lambda home=None: None)
