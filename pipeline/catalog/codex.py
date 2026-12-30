"""Codex CLI backend: translate an audio chunk with a model served through a ChatGPT plan.

`codex exec` runs headless, signed in with the user's ChatGPT account (`codex login`). Codex
has no audio flag, but its video-understanding tool hears the audio track of an MP4, so each
chunk is wrapped in an MP4 with a blank picture and the model is asked to listen to all of it
and answer in the chunk JSON schema (`--output-schema`).

Usage is metered by the plan, in a 5-hour window and a weekly window, shared with the user's
own ChatGPT use. After every run the latest reading (from the session's rollout file) is saved
to data/raw/codex_limits.json. Each window has a cap: by default it ramps linearly from 0% when
the window starts to its ceiling (CATALOG_CODEX_MAX_5H / CATALOG_CODEX_MAX_WEEK) when it resets
(CATALOG_CODEX_RAMP=0 for a flat ceiling). While usage is above either window's current cap,
the model is treated as out of quota until the cap catches up with the usage (or the window
resets). So the pipeline spreads its work across each window, leaving room early on for the
user's own use, and uses what would otherwise expire unused near the reset.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from . import audio, config

log = logging.getLogger(__name__)

LIMITS_FILE = config.RAW / "codex_limits.json"
WORK_DIR = config.RAW / "codex"
# When the plan reports its limit was hit but gives no reset time, try again after this long.
LIMIT_FALLBACK_WAIT = 3600.0
DELETE_TIMEOUT = 60.0

INSTRUCTIONS = """\

The audio for this clip is the file `clip.mp4` in the current directory: an MP4 with a blank \
picture, so only its audio matters ({length} long). Listen to ALL of it natively with your \
video understanding tool, in consecutive windows from 0:00 to the very end; do not skip or \
sample. Do not run shell commands and do not read or create any other files.
Your final answer is the complete translation as JSON in the required schema, with \
timestamps (MM:SS) measured from the start of the clip.\
"""


class CodexLimited(RuntimeError):
    """The plan's usage is over the configured ceiling (or its limit was hit)."""

    def __init__(self, message: str, until: float) -> None:
        super().__init__(message)
        self.until = until


class CodexUnavailable(RuntimeError):
    """Codex can't run at all here (not installed, not signed in)."""


def strict_schema(model: type[BaseModel]) -> dict:
    """The model's JSON schema in the strict form structured outputs require: $refs inlined,
    every property required and no additional properties."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def fix(node: Any) -> Any:
        if isinstance(node, list):
            return [fix(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return fix(defs[node["$ref"].split("/")[-1]])
        out = {k: fix(v) for k, v in node.items() if k not in ("title", "default")}
        if out.get("type") == "object":
            out["additionalProperties"] = False
            out["required"] = list(out.get("properties", {}))
        return out

    return fix(schema)


def parse_events(stdout: str) -> tuple[str | None, list[str], dict | None]:
    """From `codex exec --json` output: (thread id, error messages, token usage)."""
    thread, errors, usage = None, [], None
    for line in stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e.get("type")
        if kind == "thread.started":
            thread = e.get("thread_id")
        elif kind == "turn.completed":
            usage = e.get("usage")
        elif kind in ("error", "turn.failed"):
            err = e.get("error") or e.get("message") or e
            errors.append(err.get("message", str(err)) if isinstance(err, dict) else str(err))
    return thread, errors, usage


def read_rate_limits(thread_id: str, home: Path | None = None) -> dict | None:
    """The last usage reading recorded in a Codex session's rollout file."""
    home = home or config.CODEX_HOME
    found = sorted((home / "sessions").glob(f"*/*/*/rollout-*{thread_id}.jsonl"))
    if not found:
        return None
    last = None
    with found[-1].open(encoding="utf-8") as f:
        for line in f:
            if '"rate_limits"' not in line:
                continue
            try:
                payload = json.loads(line).get("payload", {})
            except ValueError:
                continue
            if payload.get("rate_limits"):
                last = payload["rate_limits"]
    return last


def _windows() -> list[tuple[str, float]]:
    """(rate-limit key, ceiling) per window, read at call time."""
    return [("primary", config.CODEX_MAX_5H), ("secondary", config.CODEX_MAX_WEEK)]


def window_cap(window: dict, ceiling: float, now: float) -> tuple[float, float]:
    """(the window's cap right now, when usage is next allowed: 0 if now).

    With the ramp, the cap grows linearly from 0 at the window's start to `ceiling` at its
    reset, and usage is allowed while it is at or below the cap; when it's above, the wait is
    until the cap reaches it. A window that has already reset (or has no reading) has nothing
    against it: the next run starts a fresh one."""
    used = window.get("used_percent") or 0.0
    resets_at = window.get("resets_at")
    if not resets_at:
        return ceiling, (now + LIMIT_FALLBACK_WAIT if used >= ceiling else 0.0)
    if resets_at <= now:
        return ceiling, 0.0
    if used >= ceiling:
        return _ramp(window, ceiling, now), resets_at
    if not config.CODEX_RAMP or not window.get("window_minutes"):
        return ceiling, 0.0
    length = window["window_minutes"] * 60
    start = resets_at - length
    cap = _ramp(window, ceiling, now)
    return cap, (start + used / ceiling * length if used > cap else 0.0)


def _ramp(window: dict, ceiling: float, now: float) -> float:
    if not config.CODEX_RAMP or not window.get("window_minutes") or not window.get("resets_at"):
        return ceiling
    length = window["window_minutes"] * 60
    elapsed = now - (window["resets_at"] - length)
    return ceiling * min(max(elapsed / length, 0.0), 1.0)


def remove_rollouts(thread_id: str, home: Path | None = None) -> None:
    """Delete a finished session's rollout files: they hold the whole conversation, including
    every page of audio (tens of MB per chunk), and would fill the disk."""
    home = home or config.CODEX_HOME
    for f in (home / "sessions").glob(f"*/*/*/rollout-*{thread_id}.jsonl"):
        f.unlink(missing_ok=True)


def _text(output: str | bytes | None) -> str:
    """Captured output as text: TimeoutExpired carries bytes even for text-mode runs."""
    return output.decode(errors="replace") if isinstance(output, bytes) else output or ""


def parse_answer[M: BaseModel](text: str, schema: type[M]) -> M:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    return schema.model_validate_json(text)


class Codex:
    def __init__(
        self,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        clock: Callable[[], float] = time.time,
        limits_file: Path | None = None,
    ) -> None:
        self._run = run
        self._now = clock
        self.limits_file = limits_file or LIMITS_FILE

    # ---- usage limits ------------------------------------------------------------------------

    def limits(self) -> dict:
        try:
            return json.loads(self.limits_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_limits(self, data: dict) -> None:
        self.limits_file.parent.mkdir(parents=True, exist_ok=True)
        self.limits_file.write_text(json.dumps(data, indent=1))

    def record_reading(self, rate_limits: dict) -> None:
        data = self.limits()
        data.update({"at": self._now(), "rate_limits": rate_limits})
        self._save_limits(data)

    def record_limit_hit(self, until: float) -> None:
        data = self.limits()
        data["limit_hit_until"] = until
        self._save_limits(data)

    def blocked_until(self) -> float:
        """When Codex models may be used again: 0 if now, else the latest time at which every
        window's cap allows the last reading's usage (or a reported limit hit expires)."""
        now = self._now()
        data = self.limits()
        until = data.get("limit_hit_until") or 0.0
        rl = data.get("rate_limits") or {}
        for key, ceiling in _windows():
            until = max(until, window_cap(rl.get(key) or {}, ceiling, now)[1])
        return until if until > now else 0.0

    def usage_note(self) -> str:
        """A one-line summary of the last reading, for `catalog status`."""
        data = self.limits()
        rl = data.get("rate_limits")
        if not rl:
            return "no reading yet"
        parts = []
        now = self._now()
        for (key, ceiling), name in zip(_windows(), ("5-hour", "weekly"), strict=True):
            w = rl.get(key) or {}
            reset = time.strftime("%a %H:%M", time.localtime(w.get("resets_at") or 0))
            cap = window_cap(w, ceiling, now)[0]
            parts.append(
                f"{name} {w.get('used_percent', '?')}% (cap now {cap:.0f}% of {ceiling:.0f}%, "
                f"resets {reset})"
            )
        at = time.strftime("%Y-%m-%d %H:%M", time.localtime(data.get("at") or 0))
        return f"{', '.join(parts)}; read {at}"

    def delete_session(self, thread_id: str) -> None:
        """Delete a finished session for good. Codex also keeps the conversation in its history
        database (1-2 MB per chunk), which only `codex delete` clears."""
        try:
            proc = self._run(
                [config.CODEX_BIN, "delete", "--force", thread_id],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=DELETE_TIMEOUT,
            )
            if proc.returncode != 0:
                log.warning("codex delete %s failed: %s", thread_id, (proc.stderr or "").strip())
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("codex delete %s failed: %s", thread_id, e)
        remove_rollouts(thread_id)  # the biggest part, even if the delete failed

    # ---- requests ----------------------------------------------------------------------------

    def generate[M: BaseModel](
        self, model: str, contents: list, schema: type[M], system: str | None
    ) -> M:
        """Run one headless Codex turn on the audio in `contents` and parse the answer.

        Raises CodexLimited when usage is over the ceiling (before or after the run),
        CodexUnavailable when Codex can't run, and ValueError for a failed or unusable turn."""
        blocked = self.blocked_until()
        if blocked:
            raise CodexLimited("Codex usage is over the configured ceiling", blocked)
        audio_bytes, texts = _split_contents(contents)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(dir=WORK_DIR))
        try:
            src = work / "clip.ogg"
            src.write_bytes(audio_bytes)
            length = audio.probe_duration(src)
            _to_mp4(src, work / "clip.mp4", length)
            (work / "schema.json").write_text(json.dumps(strict_schema(schema)))
            prompt = "\n\n".join([*(t for t in [system] if t), *texts])
            prompt += INSTRUCTIONS.format(length=_fmt(length))
            out = work / "answer.json"
            cmd = [
                config.CODEX_BIN,
                "exec",
                "-m",
                model,
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-c",
                'approval_policy="never"',
                "--json",
                "--output-schema",
                str(work / "schema.json"),
                "-o",
                str(out),
                "-",
            ]
            try:
                proc = self._run(
                    cmd,
                    input=prompt,
                    cwd=work,
                    capture_output=True,
                    text=True,
                    timeout=config.CODEX_TIMEOUT,
                )
            except FileNotFoundError as e:
                raise CodexUnavailable(
                    f"{config.CODEX_BIN} not found; install the Codex CLI"
                ) from e
            except subprocess.TimeoutExpired as e:
                if thread := parse_events(_text(e.stdout))[0]:
                    self.delete_session(thread)
                raise ValueError(f"codex exec timed out after {config.CODEX_TIMEOUT:.0f}s") from e
            thread, errors, usage = parse_events(proc.stdout or "")
            if thread:
                if rl := read_rate_limits(thread):
                    self.record_reading(rl)
                self.delete_session(thread)
            message = " | ".join(errors) or (proc.stderr or "").strip()[-500:]
            if proc.returncode != 0 or errors:
                lowered = message.lower()
                if "usage limit" in lowered or "usage_limit" in lowered or "rate limit" in lowered:
                    until = self.blocked_until() or self._now() + LIMIT_FALLBACK_WAIT
                    self.record_limit_hit(until)
                    raise CodexLimited(f"Codex usage limit: {message}", until)
                if "not logged in" in lowered or "codex login" in lowered:
                    raise CodexUnavailable(f"Codex is not signed in (`codex login`): {message}")
                raise ValueError(f"codex exec failed ({proc.returncode}): {message}")
            if not out.exists() or not out.read_text().strip():
                raise ValueError("codex exec gave no final answer")
            result = parse_answer(out.read_text(encoding="utf-8"), schema)
            log.debug("%s usage: %s", model, usage)
            return result
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _split_contents(contents: list) -> tuple[bytes, list[str]]:
    """The audio bytes and text parts of a Gemini-style `contents` list."""
    audio_bytes: bytes | None = None
    texts: list[str] = []
    for part in contents:
        if isinstance(part, str):
            texts.append(part)
        elif getattr(part, "inline_data", None) is not None:
            if audio_bytes is not None:
                raise ValueError("Codex backend takes one audio part per request")
            audio_bytes = part.inline_data.data
        elif getattr(part, "text", None):
            texts.append(part.text)
    if audio_bytes is None:
        raise ValueError("Codex backend needs an audio part")
    return audio_bytes, texts


def _to_mp4(src: Path, dest: Path, length: float) -> None:
    """Wrap audio in an MP4 with a tiny black 1 fps picture (the video tool rejects files
    without a video track)."""
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=1",
            "-i",
            str(src),
            "-t",
            f"{length:.3f}",
            "-c:v",
            "libx264",
            "-tune",
            "stillimage",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )


def _fmt(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 60}:{s % 60:02d}"
