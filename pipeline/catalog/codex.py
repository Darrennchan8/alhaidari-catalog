"""Codex CLI backend: translate an audio chunk with a model served through a ChatGPT plan.

`codex exec` runs headless, signed in with the user's ChatGPT account (`codex login`). Codex
has no audio flag, but its video-understanding tool hears the audio track of an MP4, so each
chunk is wrapped in an MP4 with a blank picture and the model is asked to listen to all of it
and answer in the chunk JSON schema (`--output-schema`).

Usage is metered by the plan, in a 5-hour window and a weekly window, shared with the user's
own ChatGPT/Codex use. Before deciding whether to run, the backend reads live limits from the
Codex app-server (`account/rateLimits/read`, via the local control socket when present or a
short-lived `codex app-server` subprocess), falling back to data/raw/codex_limits.json.

Quota policy (low-priority background batch):
- Weekly window: back-loaded curve `max(0, max_week - burn_rate * hours_to_reset)`, leaving the
  weekly pool untouched until the final ~48h before reset (or sooner/later depending on how much
  the user has already used). Set CATALOG_CODEX_WEEK_BURN_RATE=0 or use `astra-loop burn` for a
  flat weekly ceiling.
- 5-hour window: flat ceiling (CATALOG_CODEX_MAX_5H, default 80%), rising to CATALOG_CODEX_MAX_WEEK
  (95%) in the final CATALOG_CODEX_FINAL_HOURS (6h) before the weekly reset.
- User yielding: pauses for CATALOG_CODEX_USER_COOLDOWN (30 min) whenever live usage rose outside
  the loop (dropped in the final hours), and always yields while a local Codex thread has an active
  turn running.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import select
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from . import audio, config

log = logging.getLogger(__name__)

LIMITS_FILE = config.RAW / "codex_limits.json"
WORK_DIR = config.RAW / "codex"
# When the plan reports its limit was hit but gives no reset time, try again after this long.
LIMIT_FALLBACK_WAIT = 3600.0
# Pause duration when a local Codex thread is actively running a turn.
ACTIVE_THREAD_WAIT = 300.0
# Minimum external usage rise (%) to treat as user activity (ignores ~1% reporting lag).
USER_ACTIVITY_DELTA = 2.0
# Avoid redundant live probes within a few seconds of each other.
LIVE_CACHE_TTL = 5.0
PROBE_TIMEOUT = 10.0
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


@dataclass
class LiveStatus:
    """Live plan limits and local session state from the Codex app-server."""

    rate_limits: dict | None = None
    active_threads: int = 0
    ordinary_usage_allowed: bool | None = None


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


def _normalize_window(win: Any) -> dict | None:
    if not isinstance(win, dict):
        return None
    used = win.get("used_percent")
    if used is None:
        used = win.get("usedPercent")
    mins = win.get("window_minutes")
    if mins is None:
        mins = win.get("windowDurationMins")
    resets = win.get("resets_at")
    if resets is None:
        resets = win.get("resetsAt")
    return {
        "used_percent": float(used) if used is not None else 0.0,
        "window_minutes": int(mins) if mins is not None else None,
        "resets_at": float(resets) if resets is not None else None,
    }


def normalize_rate_limits(raw: Any) -> dict | None:
    """Normalize rate-limit payloads from either rollout files (snake_case) or app-server RPC
    (camelCase), selecting the `codex` bucket and ignoring non-codex entries (e.g. `premium`)."""
    if not isinstance(raw, dict):
        return None
    if "rateLimitsByLimitId" in raw or "rateLimits" in raw:
        by_id = raw.get("rateLimitsByLimitId") or {}
        bucket = by_id.get("codex") if isinstance(by_id, dict) else None
        if bucket is None:
            bucket = raw.get("rateLimits")
        return normalize_rate_limits(bucket)
    limit_id = raw.get("limit_id") if "limit_id" in raw else raw.get("limitId")
    if limit_id not in (None, "codex"):
        return None
    primary = _normalize_window(raw.get("primary"))
    secondary = _normalize_window(raw.get("secondary"))
    if primary is None and secondary is None:
        return None
    return {
        "limit_id": limit_id or "codex",
        "primary": primary,
        "secondary": secondary,
        "plan_type": raw.get("plan_type") or raw.get("planType"),
        "rate_limit_reached_type": (
            raw.get("rate_limit_reached_type")
            if "rate_limit_reached_type" in raw
            else raw.get("rateLimitReachedType")
        ),
    }


def read_rate_limits(thread_id: str, home: Path | None = None) -> dict | None:
    """The last Codex usage reading recorded in a Codex session's rollout file."""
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
            if normalized := normalize_rate_limits(payload.get("rate_limits")):
                last = normalized
    return last


class _AppServerSocket:
    """Minimal WebSocket JSON-RPC client for the running Codex app-server control socket."""

    def __init__(self, path: Path, timeout: float = 5.0) -> None:
        self._sock = socket.socket(socket.AF_UNIX)
        self._sock.settimeout(timeout)
        self._sock.connect(str(path))
        key = base64.b64encode(os.urandom(16)).decode()
        self._sock.sendall(
            (
                "GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n"
            ).encode()
        )
        self._file = self._sock.makefile("rb")
        if b" 101 " not in self._file.readline():
            self.close()
            raise ConnectionError("app-server control socket rejected WebSocket upgrade")
        while self._file.readline().strip():
            pass
        self._id = 0
        self.call(
            "initialize",
            {
                "clientInfo": {"name": "alhaidari-catalog", "version": "1"},
                "capabilities": {"experimentalApi": True},
            },
        )
        self._send(1, json.dumps({"method": "initialized"}).encode())

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._file.close()
        with contextlib.suppress(OSError):
            self._sock.close()

    def __enter__(self) -> _AppServerSocket:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _send(self, opcode: int, data: bytes) -> None:
        mask = os.urandom(4)
        size = len(data)
        head = bytes([0x80 | opcode])
        if size < 126:
            head += bytes([0x80 | size])
        elif size < 65536:
            head += bytes([0xFE]) + struct.pack(">H", size)
        else:
            head += bytes([0xFF]) + struct.pack(">Q", size)
        self._sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv_exact(self, n: int) -> bytes:
        buf = self._file.read(n)
        if len(buf) < n:
            raise ConnectionError("app-server socket closed")
        return buf

    def _message(self) -> dict:
        text = b""
        while True:
            first, second = self._recv_exact(2)
            size = second & 0x7F
            if size == 126:
                size = struct.unpack(">H", self._recv_exact(2))[0]
            elif size == 127:
                size = struct.unpack(">Q", self._recv_exact(8))[0]
            data = self._recv_exact(size)
            opcode = first & 0x0F
            if opcode == 8:
                raise ConnectionError("app-server socket closed")
            if opcode == 9:
                self._send(10, data)
            elif opcode < 3:
                text += data
                if first & 0x80:
                    return json.loads(text)

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        req: dict[str, Any] = {"id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        self._send(1, json.dumps(req).encode())
        while True:
            reply = self._message()
            if reply.get("id") == self._id and "method" not in reply:
                if "error" in reply:
                    raise RuntimeError(reply["error"].get("message", str(reply["error"])))
                return reply["result"]


def _count_active_threads(client: _AppServerSocket) -> int:
    count = 0
    cursor = None
    while True:
        page = client.call("thread/loaded/list", {"cursor": cursor} if cursor else {})
        for thread_id in page.get("data") or []:
            thread = (client.call("thread/read", {"threadId": thread_id}) or {}).get("thread") or {}
            if (thread.get("status") or {}).get("type") != "active":
                continue
            source = thread.get("source")
            if (
                thread.get("parentThreadId")
                or thread.get("ephemeral")
                or (isinstance(source, dict) and "subAgent" in source)
            ):
                continue
            count += 1
        cursor = page.get("nextCursor")
        if not cursor:
            return count


def _probe_socket(home: Path) -> LiveStatus | None:
    sock_path = home / "app-server-control" / "app-server-control.sock"
    if not sock_path.exists():
        return None
    try:
        with _AppServerSocket(sock_path, timeout=min(PROBE_TIMEOUT, 5.0)) as client:
            res = client.call("account/rateLimits/read")
            active = _count_active_threads(client)
        return LiveStatus(
            rate_limits=normalize_rate_limits(res),
            active_threads=active,
            ordinary_usage_allowed=res.get("ordinaryUsageAllowed"),
        )
    except Exception as e:
        log.debug("Codex app-server socket probe failed: %s", e)
        return None


def _probe_stdio(timeout: float = PROBE_TIMEOUT) -> LiveStatus | None:
    """Portable fallback: spawn `codex app-server` over stdio and query `account/rateLimits/read`."""
    try:
        proc = subprocess.Popen(
            [config.CODEX_BIN, "app-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError as e:
        log.debug("codex app-server stdio probe failed to start: %s", e)
        return None
    try:
        assert proc.stdin is not None and proc.stdout is not None
        for msg in (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "alhaidari-catalog", "version": "1"}},
            },
            {"jsonrpc": "2.0", "method": "initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read"},
        ):
            proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.debug("codex app-server stdio probe timed out")
                return None
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                log.debug("codex app-server stdio probe timed out")
                return None
            line = proc.stdout.readline()
            if not line:
                return None
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("id") == 2:
                if "error" in obj:
                    log.debug("codex app-server rateLimits error: %s", obj["error"])
                    return None
                res = obj.get("result") or {}
                return LiveStatus(
                    rate_limits=normalize_rate_limits(res),
                    active_threads=0,
                    ordinary_usage_allowed=res.get("ordinaryUsageAllowed"),
                )
    except Exception as e:
        log.debug("codex app-server stdio probe failed: %s", e)
        return None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def read_live_status(home: Path | None = None) -> LiveStatus | None:
    """Read live plan rate limits (and active local turns when the control socket is present)."""
    home = home or config.CODEX_HOME
    return _probe_socket(home) or _probe_stdio()


# ---- quota policy ----------------------------------------------------------------------------


def in_final_hours(secondary: dict, now: float) -> bool:
    """True during the final CATALOG_CODEX_FINAL_HOURS before the active weekly window resets."""
    resets_at = secondary.get("resets_at")
    return bool(resets_at and now < resets_at <= now + config.CODEX_FINAL_HOURS * 3600.0)


def primary_cap(primary: dict, secondary: dict, now: float) -> tuple[float, float]:
    """(5-hour cap right now, when usage is next allowed: 0 if now).

    Flat ceiling (CATALOG_CODEX_MAX_5H), raised to max(CODEX_MAX_5H, CODEX_MAX_WEEK) in the
    final hours before the weekly reset."""
    ceiling = (
        max(config.CODEX_MAX_5H, config.CODEX_MAX_WEEK)
        if in_final_hours(secondary, now)
        else config.CODEX_MAX_5H
    )
    used = float(primary.get("used_percent") or 0.0)
    resets_at = primary.get("resets_at")
    if not resets_at:
        return ceiling, (now + LIMIT_FALLBACK_WAIT if used >= ceiling else 0.0)
    if resets_at <= now:
        return ceiling, 0.0
    return ceiling, (float(resets_at) if used >= ceiling else 0.0)


def weekly_cap(secondary: dict, now: float, *, burning: bool = False) -> tuple[float, float]:
    """(weekly cap right now, when usage is next allowed: 0 if now).

    Back-loaded curve: `max(0, ceiling - rate * hours_to_reset)`. Leaves the weekly pool
    untouched early in the week and burns leftover quota before reset. A fresh or expired
    weekly window allows a chunk to start the clock; `burning=True` (or rate <= 0) applies a
    flat ceiling."""
    ceiling = config.CODEX_MAX_WEEK
    used = float(secondary.get("used_percent") or 0.0)
    resets_at = secondary.get("resets_at")
    if not resets_at:
        return ceiling, (now + LIMIT_FALLBACK_WAIT if used >= ceiling else 0.0)
    if resets_at <= now:
        return ceiling, 0.0
    rate = config.CODEX_WEEK_BURN_RATE
    flat = burning or config.CODEX_BURN or rate <= 0
    hours_left = (resets_at - now) / 3600.0
    cap = ceiling if flat else max(0.0, ceiling - rate * hours_left)
    if used >= ceiling:
        return cap, float(resets_at)
    if flat:
        return ceiling, 0.0
    if cap > 0.0 and used <= cap:
        return cap, 0.0
    unlock = float(resets_at) - ((ceiling - used) / rate) * 3600.0
    return cap, (unlock if unlock > now else 0.0)


def _external_usage_increased(prev: dict, curr: dict, now: float) -> bool:
    """True when `curr` shows usage rising outside the loop (either within the same window or
    because a new window was opened and used while the loop was idle)."""
    if not prev:
        return False
    for key in ("primary", "secondary"):
        cw = curr.get(key) or {}
        pw = prev.get(key) or {}
        c_reset = cw.get("resets_at")
        c_used = float(cw.get("used_percent") or 0.0)
        if not c_reset or c_reset <= now:
            continue
        p_reset = pw.get("resets_at")
        p_used = float(pw.get("used_percent") or 0.0)
        if p_reset == c_reset:
            if c_used - p_used >= USER_ACTIVITY_DELTA:
                return True
        elif c_used >= USER_ACTIVITY_DELTA:
            return True
    return False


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
        probe: Callable[[], LiveStatus | None] | None = None,
    ) -> None:
        self._run = run
        self._now = clock
        self.limits_file = limits_file or LIMITS_FILE
        self._probe = probe if probe is not None else read_live_status
        self._last_probe_at: float = -1e18
        self._active_threads: int = 0

    # ---- usage limits ------------------------------------------------------------------------

    def limits(self) -> dict:
        try:
            return json.loads(self.limits_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save_limits(self, data: dict) -> None:
        self.limits_file.parent.mkdir(parents=True, exist_ok=True)
        self.limits_file.write_text(json.dumps(data, indent=1))

    def refresh(self, *, force: bool = False) -> LiveStatus | None:
        """Query live Codex limits/active threads and update cached state (detecting external
        user activity and clearing stale limit hits if the plan reset early)."""
        now = self._now()
        if not force and now - self._last_probe_at < LIVE_CACHE_TTL:
            return None
        self._last_probe_at = now
        live = self._probe()
        if live is None:
            self._active_threads = 0
            return None
        self._active_threads = live.active_threads
        if live.rate_limits:
            data = self.limits()
            prev_rl = normalize_rate_limits(data.get("rate_limits")) or {}
            if _external_usage_increased(prev_rl, live.rate_limits, now):
                data["user_active_until"] = now + config.CODEX_USER_COOLDOWN
            data["at"] = now
            data["rate_limits"] = live.rate_limits
            if (
                live.ordinary_usage_allowed is not False
                and not live.rate_limits.get("rate_limit_reached_type")
            ):
                data.pop("limit_hit_until", None)
            self._save_limits(data)
        return live

    def record_reading(self, rate_limits: dict) -> None:
        normalized = normalize_rate_limits(rate_limits)
        if not normalized:
            return
        now = self._now()
        data = self.limits()
        data.update({"at": now, "rate_limits": normalized})
        if not normalized.get("rate_limit_reached_type"):
            data.pop("limit_hit_until", None)
        self._save_limits(data)
        self._last_probe_at = now  # fresh reading from our own chunk

    def record_limit_hit(self, until: float) -> None:
        data = self.limits()
        data["limit_hit_until"] = until
        self._save_limits(data)

    def set_burn_until(self, until: float | None) -> None:
        """Ignore the back-loaded weekly curve until `until` (or clear override when None/<=0)."""
        data = self.limits()
        if until and until > 0:
            data["burn_until"] = float(until)
        else:
            data.pop("burn_until", None)
        self._save_limits(data)

    def is_burning(self, now: float | None = None) -> bool:
        now = self._now() if now is None else now
        return config.CODEX_BURN or (self.limits().get("burn_until") or 0.0) > now

    def _evaluate(self, now: float) -> tuple[float, str | None]:
        """Compute (blocked_until, human reason) from current cached limits and active state."""
        data = self.limits()
        rl = normalize_rate_limits(data.get("rate_limits")) or {}
        primary = rl.get("primary") or {}
        secondary = rl.get("secondary") or {}
        burning = config.CODEX_BURN or (data.get("burn_until") or 0.0) > now
        final = in_final_hours(secondary, now)

        reasons: list[tuple[float, str]] = []
        if (hit := data.get("limit_hit_until") or 0.0) > now:
            reasons.append((float(hit), "usage limit"))
        _, p_until = primary_cap(primary, secondary, now)
        if p_until > now:
            reasons.append((p_until, "5-hour cap"))
        _, w_until = weekly_cap(secondary, now, burning=burning)
        if w_until > now:
            reasons.append((w_until, "weekly back-load"))
        if rl.get("rate_limit_reached_type") and not reasons:
            resets = [
                float(w["resets_at"])
                for w in (primary, secondary)
                if w.get("resets_at") and w["resets_at"] > now
            ]
            reasons.append((min(resets) if resets else now + LIMIT_FALLBACK_WAIT, "plan limit"))
        if self._active_threads > 0:
            reasons.append((now + ACTIVE_THREAD_WAIT, "active Codex session"))
        if not final and (user_until := data.get("user_active_until") or 0.0) > now:
            reasons.append((float(user_until), "user active"))

        if not reasons:
            return 0.0, None
        until, reason = max(reasons, key=lambda r: r[0])
        return until, reason

    def blocked_until(self, *, refresh: bool = True) -> float:
        """When Codex models may be used again: 0 if now, else the time at which every window
        and user-yield guard allows usage."""
        if refresh:
            self.refresh()
        return self._evaluate(self._now())[0]

    def pause_reason(self) -> str | None:
        """Why Codex is currently paused (assuming recent refresh), or None if available."""
        return self._evaluate(self._now())[1]

    def usage_note(self) -> str:
        """A one-line summary of the latest reading and active caps, for `catalog status`."""
        data = self.limits()
        rl = normalize_rate_limits(data.get("rate_limits"))
        if not rl:
            return "no reading yet"
        now = self._now()
        primary = rl.get("primary") or {}
        secondary = rl.get("secondary") or {}
        burning = config.CODEX_BURN or (data.get("burn_until") or 0.0) > now
        p_cap, _ = primary_cap(primary, secondary, now)
        w_cap, _ = weekly_cap(secondary, now, burning=burning)

        def fmt_reset(w: dict) -> str:
            ts = w.get("resets_at")
            return time.strftime("%a %H:%M", time.localtime(ts)) if ts else "?"

        parts = [
            f"5-hour {primary.get('used_percent', '?')}% (cap {p_cap:.0f}%, resets {fmt_reset(primary)})",
            f"weekly {secondary.get('used_percent', '?')}% "
            f"(cap {w_cap:.0f}% of {config.CODEX_MAX_WEEK:.0f}%, resets {fmt_reset(secondary)})",
        ]
        if burning:
            bu = data.get("burn_until")
            until_s = time.strftime("%a %H:%M", time.localtime(bu)) if bu and bu > now else "env"
            parts.append(f"burn override ({until_s})")
        if self._active_threads > 0:
            parts.append(f"{self._active_threads} active session(s)")
        elif not in_final_hours(secondary, now) and (u := data.get("user_active_until") or 0.0) > now:
            parts.append(f"yielding to user until {time.strftime('%H:%M', time.localtime(u))}")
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

        Raises CodexLimited when usage is over the ceiling or yielding to the user,
        CodexUnavailable when Codex can't run, and ValueError for a failed or unusable turn."""
        blocked = self.blocked_until()
        if blocked:
            reason = self.pause_reason() or "configured ceiling"
            raise CodexLimited(f"Codex paused ({reason})", blocked)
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
                # Prefer a fresh live reading after our own chunk (avoids rollout lag) so our
                # own chunk isn't mistaken for external user activity on the next check.
                live = self._probe()
                if live is not None:
                    self._active_threads = live.active_threads
                rl = (live.rate_limits if live else None) or read_rate_limits(thread)
                if rl:
                    self.record_reading(rl)
                self.delete_session(thread)
            message = " | ".join(errors) or (proc.stderr or "").strip()[-500:]
            if proc.returncode != 0 or errors:
                lowered = message.lower()
                if "usage limit" in lowered or "usage_limit" in lowered or "rate limit" in lowered:
                    until = self.blocked_until(refresh=False) or self._now() + LIMIT_FALLBACK_WAIT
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
