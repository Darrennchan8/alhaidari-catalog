"""Stage: English dubs by direct speech-to-speech translation (Gemini Live Translate).

The Arabic audio is streamed in real time to the Live Translate model, which answers with
English speech that follows the speaker's pacing and intonation (by default in a replica of the
speaker's own voice). No transcript or text-to-speech is involved. Videos are cut at pauses
into pieces of at most ~50 minutes (a session lasts at most 60), each piece is one session,
and finished pieces are cached so an interrupted video resumes where it stopped.

The English is laid on the video's timeline (arrival time minus the model's ~2 s delay, never
overlapping itself) and mixed over the original, which is turned down only while English is
being spoken. Output is private: data/raw/dubs/<id>.m4a plus <id>.json (gitignored).
"""

from __future__ import annotations

import array
import asyncio
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import audio, config, prompts, ytdlp

log = logging.getLogger(__name__)

MODEL = os.getenv("CATALOG_DUB_MODEL", "gemini-4-live-translate")
# A preset voice name, or empty to replicate each speaker's own voice (the model's default).
VOICE = os.getenv("CATALOG_DUB_VOICE", "")
DUB_DIR = config.RAW / "dubs"
WORK_DIR = config.RAW / "dub-work"
PIECE_SECONDS = 40 * 60  # pieces end up 20-50 minutes, under the 60-minute session limit
IN_RATE, OUT_RATE = 16_000, 24_000
CHUNK_BYTES = IN_RATE * 2 // 10  # 100 ms of 16-bit mono, as the model expects
LATENCY = 2.0  # how far the translation runs behind the speaker (measured ~1.7-2.9 s)
MAX_TEMPO = 1.25  # fastest the English is sped up to catch up when it falls behind
CATCH_UP = 1.0  # lag (s) tolerated before speeding up
PHRASE_GAP = 0.15  # minimum pause kept between phrases
TAIL = 10.0  # seconds to wait for the last translation after the audio ends
LEVEL_RATE = 100  # envelope samples per second
SPEECH_LEVEL = 0.006  # mean |amplitude| (full scale 1.0) above which the dub counts as speaking
HOLD, DUCK, FADE_IN, FADE_OUT = 0.8, 0.12, 0.3, 0.6
# Where finished dubs go (an rclone destination, e.g. "gdrive:Al-Haydari dubs"); each one is
# moved there and deleted locally. Empty: keep them in DUB_DIR.
REMOTE = os.getenv("CATALOG_DUB_REMOTE", "")
# Dubbing can use its own Gemini API key (e.g. a project on the free tier); default: the main one.
API_KEY = os.getenv("CATALOG_DUB_API_KEY") or config.GEMINI_API_KEY
MIN_FREE_GB = float(os.getenv("CATALOG_DUB_MIN_FREE_GB", "2.0"))


# Stop a run after this many consecutive download failures (avoids hammering YouTube when
# rate-limited or prompted for cookies; dub-loop retries on its next interval).
MAX_CONSECUTIVE_DOWNLOAD_FAILURES = 3


class DubQuota(RuntimeError):
    """The model refused for quota or rate reasons; try again later."""


class DubBilling(RuntimeError):
    """The project can't pay (e.g. prepaid credits used up): stop dubbing altogether."""


@dataclass
class Piece:
    index: int
    start: float
    end: float


# ---- pure helpers (tested) ------------------------------------------------------------------


def plan_phrases(
    phrases: list[tuple[float, float]], latency: float = LATENCY
) -> list[tuple[float, float]]:
    """(start, tempo) on the timeline for each English phrase, given (arrival seconds, duration).

    A phrase belongs at its arrival minus `latency`. English often takes longer to say than the
    Arabic, so a phrase may have to wait for the previous one to finish; then, like an
    interpreter catching up, it is sped up (at most MAX_TEMPO) to get back within CATCH_UP of
    where it belongs by the time it ends."""
    out, cursor = [], 0.0
    for arrival, dur in phrases:
        target = max(arrival - latency, 0.0)
        start = max(target, cursor + PHRASE_GAP if out else target)
        lag = start - target
        tempo = 1.0
        if lag > CATCH_UP and dur > 0:
            room = dur - (lag - CATCH_UP)
            tempo = MAX_TEMPO if room <= 0 else min(MAX_TEMPO, max(1.0, dur / room))
        out.append((start, tempo))
        cursor = start + dur / tempo
    return out


def split_phrases(chunks: list[tuple[float, bytes]]) -> list[tuple[float, bytes]]:
    """Group the model's audio chunks into phrases, dropping the silent chunks between them:
    (arrival of the first chunk, 24 kHz PCM)."""
    phrases: list[tuple[float, bytes]] = []
    current: list[bytes] = []
    started = 0.0
    floor = SPEECH_LEVEL * 32768
    for at, data in chunks:
        samples = array.array("h", data[: len(data) // 2 * 2])
        level = sum(abs(x) for x in samples) / max(len(samples), 1)
        if level < floor:
            if current:
                phrases.append((started, b"".join(current)))
                current = []
            continue
        if not current:
            started = at
        current.append(data)
    if current:
        phrases.append((started, b"".join(current)))
    return phrases


def duck_gain(levels: list[float], rate: int = LEVEL_RATE) -> list[float]:
    """Gain for the original audio from the dub's level envelope: DUCK while the dub speaks
    (pauses shorter than HOLD count as speech), ramping down FADE_IN before and back up over
    FADE_OUT after, 1.0 elsewhere."""
    n = len(levels)
    speaking = [lv > SPEECH_LEVEL for lv in levels]
    hold = int(HOLD * rate)
    last = -(10**9)
    for i in range(n):  # bridge short pauses
        if speaking[i]:
            if 0 < i - last <= hold:
                for j in range(last + 1, i):
                    speaking[j] = True
            last = i
    amount = [1.0 if s else 0.0 for s in speaking]
    step_out, step_in = 1 / (FADE_OUT * rate), 1 / (FADE_IN * rate)
    for i in range(1, n):  # release after speech
        amount[i] = max(amount[i], amount[i - 1] - step_out)
    for i in range(n - 2, -1, -1):  # attack ahead of speech
        amount[i] = max(amount[i], amount[i + 1] - step_in)
    return [1 - (1 - DUCK) * a for a in amount]


def plan_pieces(duration: float, silences: list[float]) -> list[Piece]:
    cuts = audio.plan_cuts(duration, silences, PIECE_SECONDS, window=120.0)
    return [Piece(i, a, b) for i, (a, b) in enumerate(itertools.pairwise(cuts))]


def system_instruction() -> str:
    return (
        "You are interpreting a recorded Arabic lecture, interview or lesson by Sayyid Kamal "
        "al-Haydari on Islamic philosophy, theology, jurisprudence, Qur'anic exegesis and hadith. "
        "Translate everything faithfully and completely into natural English, keeping technical "
        "terms consistent with this glossary:\n" + prompts.glossary_text()
    )


# ---- media ---------------------------------------------------------------------------------


def _ffmpeg(*args: str, capture: bool = False) -> bytes:
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        check=True,
        capture_output=capture,
    )
    return r.stdout if capture else b""


def _pcm16k(src: Path, piece: Piece) -> bytes:
    return _ffmpeg(
        "-ss", f"{piece.start:.3f}", "-to", f"{piece.end:.3f}", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(IN_RATE), "-f", "s16le", "-", capture=True,
    )  # fmt: skip


def _channels(src: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
         "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return int(out.strip() or 1)


def _levels(dub_wav: Path) -> list[float]:
    """Mean absolute amplitude of the dub, LEVEL_RATE times a second (computed by ffmpeg)."""
    raw = _ffmpeg(
        "-i", str(dub_wav), "-af",
        f"aformat=sample_fmts=flt,aeval='abs(val(0))',lowpass=f=20,aresample={LEVEL_RATE}",
        "-f", "f32le", "-", capture=True,
    )  # fmt: skip
    return array.array("f", raw).tolist()


def _speed_up(pcm: bytes, tempo: float) -> bytes:
    """24 kHz PCM played `tempo` times faster without changing pitch."""
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(OUT_RATE),
         "-ac", "1", "-i", "-", "-af", f"atempo={tempo:.4f}", "-f", "s16le", "-"],
        input=pcm, capture_output=True, check=True,
    )  # fmt: skip
    return r.stdout


def _write_wav(path: Path, pcm: bytes, rate: int = OUT_RATE) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def _assemble(pieces: list[Piece], work: Path, out: Path) -> None:
    """Join the pieces' English tracks on the video timeline (a piece's tail may run past its
    end into the next one's quiet start)."""
    inputs, chains = [], []
    for k, p in enumerate(pieces):
        inputs += ["-i", str(work / f"piece-{p.index:02d}.wav")]
        chains.append(f"[{k}:a]adelay={int(p.start * 1000)}:all=1[p{k}]")
    mix = "".join(f"[p{k}]" for k in range(len(pieces)))
    graph = ";".join(chains) + f";{mix}amix=inputs={len(pieces)}:normalize=0:dropout_transition=0"
    _ffmpeg(*inputs, "-filter_complex", graph, "-ar", str(OUT_RATE), "-ac", "1", str(out))


def _mix(src: Path, dub_wav: Path, gain_raw: Path, out: Path) -> None:
    downmix = "pan=mono|c0=0.5*c0+0.5*c1" if _channels(src) == 2 else "anull"
    graph = (
        f"[0:a]aresample={OUT_RATE},{downmix}[orig];"
        f"[2:a]aresample={OUT_RATE}[gain];"
        "[orig][gain]amultiply[duck];"
        f"[1:a]loudnorm=I=-18:TP=-2,aresample={OUT_RATE}[en];"
        "[duck][en]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.95:level=0[out]"
    )
    _ffmpeg(
        "-i", str(src), "-i", str(dub_wav),
        "-f", "f32le", "-ar", str(LEVEL_RATE), "-ac", "1", "-i", str(gain_raw),
        "-filter_complex", graph, "-map", "[out]", "-c:a", "aac", "-b:a", "48k",
        "-movflags", "+faststart", str(out),
    )  # fmt: skip


# ---- translation ---------------------------------------------------------------------------


async def translate(client, pcm: bytes) -> tuple[bytes, dict]:
    """Stream 16 kHz PCM to the model in real time; return the English on the piece's timeline
    (24 kHz PCM) and a record of transcripts and timing."""
    from google.genai import errors, types

    speech = (
        types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
            )
        )
        if VOICE
        else None
    )
    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        translation_config=types.TranslationConfig(
            target_language_code="en", echo_target_language=False
        ),
        speech_config=speech,
        system_instruction=system_instruction(),
    )
    chunks: list[tuple[float, bytes]] = []
    said = {"in": [], "out": []}
    try:
        async with client.aio.live.connect(model=MODEL, config=cfg) as session:
            t0 = time.monotonic()

            async def receive() -> None:
                while True:
                    async for msg in session.receive():
                        now = time.monotonic() - t0
                        if msg.go_away:
                            log.warning("dub session ending early: %s", msg.go_away)
                        sc = msg.server_content
                        if not sc:
                            continue
                        for part in (sc.model_turn.parts or []) if sc.model_turn else []:
                            if part.inline_data and part.inline_data.data:
                                chunks.append((now, part.inline_data.data))
                        if sc.input_transcription and sc.input_transcription.text:
                            said["in"].append(sc.input_transcription.text)
                        if sc.output_transcription and sc.output_transcription.text:
                            said["out"].append(sc.output_transcription.text)

            listener = asyncio.create_task(receive())
            for n, i in enumerate(range(0, len(pcm), CHUNK_BYTES)):
                if listener.done():  # the connection dropped
                    listener.result()
                    raise RuntimeError("dub session closed before the audio was sent")
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=pcm[i : i + CHUNK_BYTES], mime_type="audio/pcm;rate=16000"
                    )
                )
                await asyncio.sleep(max(0.0, t0 + (n + 1) * 0.1 - time.monotonic()))
            await session.send_realtime_input(audio_stream_end=True)
            await asyncio.sleep(TAIL)
            listener.cancel()
    except errors.APIError as e:
        text = str(e).lower()
        if "credit" in text or "billing" in text or "prepayment" in text:
            raise DubBilling(str(e)) from e
        if e.code == 429 or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
            raise DubQuota(str(e)) from e
        raise
    phrases = await asyncio.to_thread(split_phrases, chunks)
    plan = plan_phrases([(at, len(d) / 2 / OUT_RATE) for at, d in phrases])
    placed: list[tuple[float, bytes]] = []
    for (start, tempo), (_, data) in zip(plan, phrases, strict=True):
        if tempo > 1.01:
            data = await asyncio.to_thread(_speed_up, data, tempo)
        placed.append((start, data))
    end = max((st + len(d) / 2 / OUT_RATE for st, d in placed), default=0.0)
    track = bytearray(int(max(end, len(pcm) / 2 / IN_RATE) * OUT_RATE) * 2)
    for st, d in placed:
        a = int(st * OUT_RATE) * 2
        track[a : a + len(d)] = d
    lags = sorted(
        max(st - (at - LATENCY), 0.0) for (st, _), (at, _) in zip(plan, phrases, strict=True)
    )
    words_in = len(" ".join(said["in"]).split())
    words_out = len(" ".join(said["out"]).split())
    record = {
        "input": "".join(said["in"]).strip(),
        "output": "".join(said["out"]).strip(),
        "words_in": words_in,
        "words_out": words_out,
        "phrases": len(phrases),
        "sped_up": sum(t > 1.01 for _, t in plan),
        "lag_median": round(lags[len(lags) // 2], 2) if lags else 0.0,
        "lag_p90": round(lags[int(len(lags) * 0.9)], 2) if lags else 0.0,
        "lag_max": round(lags[-1], 2) if lags else 0.0,
    }
    return bytes(track), record


# ---- per video -----------------------------------------------------------------------------


def dub_path(video_id: str) -> Path:
    return DUB_DIR / f"{video_id}.m4a"


def is_dubbed(video_id: str) -> bool:
    """Done when its metadata exists (the audio itself may have moved to REMOTE)."""
    return (DUB_DIR / f"{video_id}.json").exists()


def remote_name(video_id: str) -> str:
    """Readable path on the remote: <series>/<English title> [<id>].m4a"""
    from . import store
    from .models import Enrichment

    enr = store.maybe_model(config.ENRICH_DIR / f"{video_id}.json", Enrichment)
    title = enr.title_en if enr and enr.title_en else video_id
    series = enr.series_en if enr and enr.series_en else "Other lectures"

    def clean(text: str) -> str:
        text = re.sub(r'[\\/:*?"<>|]+', " ", text)
        return re.sub(r"\s+", " ", text).strip()[:120] or video_id

    return f"{clean(series)}/{clean(title)} [{video_id}].m4a"


def _rclone_bin() -> str | None:
    found = shutil.which("rclone")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "rclone"
    return str(local) if local.is_file() and os.access(local, os.X_OK) else None


def upload_pending() -> int:
    """Move finished dubs to REMOTE with rclone, deleting each local copy once it is uploaded.
    Returns how many were moved; stops at the first failure (retried next time)."""
    if not REMOTE:
        return 0
    rclone = _rclone_bin()
    if not rclone:
        log.warning("rclone is not installed; dubs stay in %s", DUB_DIR)
        return 0
    moved = 0
    for f in sorted(DUB_DIR.glob("*.m4a")):
        if f.name.endswith(".tmp.m4a"):
            continue
        dest = f"{REMOTE.rstrip('/')}/{remote_name(f.stem)}"
        try:
            r = subprocess.run([rclone, "moveto", str(f), dest], capture_output=True, text=True)
        except FileNotFoundError:
            log.warning("rclone is not installed; dubs stay in %s", DUB_DIR)
            return moved
        if r.returncode:
            log.warning("upload of %s failed: %s", f.name, r.stderr.strip()[-300:])
            return moved
        meta = DUB_DIR / f"{f.stem}.json"
        if meta.exists():
            info = json.loads(meta.read_text())
            info["remote"] = dest
            meta.write_text(json.dumps(info, ensure_ascii=False, indent=1))
        log.info("uploaded %s to %s", f.stem, dest)
        moved += 1
    return moved


def _find_cached_audio(video_id: str) -> Path | None:
    if not config.AUDIO_DIR.exists():
        return None
    found = [p for p in config.AUDIO_DIR.glob(f"{video_id}.*") if not p.name.endswith(".part")]
    return found[0] if found else None


async def dub_video(client, video_id: str) -> dict:
    """Dub one video (resuming from cached pieces). Returns its metadata."""
    work = WORK_DIR / video_id
    work.mkdir(parents=True, exist_ok=True)
    src = _find_cached_audio(video_id) or await asyncio.to_thread(
        ytdlp.download_audio, video_id, work
    )
    duration = await asyncio.to_thread(audio.probe_duration, src)
    silences = await asyncio.to_thread(audio.detect_silences, src)
    pieces = plan_pieces(duration, silences)
    records = []
    for p in pieces:
        wav, meta = work / f"piece-{p.index:02d}.wav", work / f"piece-{p.index:02d}.json"
        if not (wav.exists() and meta.exists()):
            log.info("%s: translating piece %d/%d (%.0f min)", video_id, p.index + 1, len(pieces),
                     (p.end - p.start) / 60)  # fmt: skip
            pcm = await asyncio.to_thread(_pcm16k, src, p)
            track, record = await translate(client, pcm)
            await asyncio.to_thread(_write_wav, wav, track)
            meta.write_text(json.dumps(record, ensure_ascii=False))
        records.append(json.loads(meta.read_text()))

    def finish() -> dict:
        dub_wav, gain_raw = work / "dub.wav", work / "gain.f32"
        _assemble(pieces, work, dub_wav)
        gain_raw.write_bytes(array.array("f", duck_gain(_levels(dub_wav))).tobytes())
        DUB_DIR.mkdir(parents=True, exist_ok=True)
        tmp = DUB_DIR / f"{video_id}.tmp.m4a"
        _mix(src, dub_wav, gain_raw, tmp)
        tmp.rename(dub_path(video_id))
        words_in = sum(r["words_in"] for r in records)
        words_out = sum(r["words_out"] for r in records)
        info = {
            "id": video_id,
            "model": MODEL,
            "voice": VOICE or "replica",
            "created_at": datetime.now(UTC).isoformat(),
            "duration": round(duration, 2),
            "latency": LATENCY,
            "pieces": [
                {"start": p.start, "end": p.end, **r} for p, r in zip(pieces, records, strict=True)
            ],
            "words_in": words_in,
            "words_out": words_out,
            "problem": (
                f"little English ({words_out} words for {words_in} Arabic)"
                if words_in > 50 and words_out < 0.5 * words_in
                else None
            ),
        }
        (DUB_DIR / f"{video_id}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        shutil.rmtree(work, ignore_errors=True)
        return info

    return await asyncio.to_thread(finish)


# ---- many videos ---------------------------------------------------------------------------


async def dub_many(
    video_ids: list[str],
    workers: int = 4,
    limit: int = 0,
    make_client: Callable[[], object] | None = None,
) -> int:
    """Dub videos in order with `workers` concurrent sessions. Backs off on quota errors, skips
    a video after repeated failures, and stops when the disk gets too full. Returns the count."""
    if make_client is None:
        from google import genai

        def make_client():
            return genai.Client(api_key=API_KEY, http_options={"api_version": "v1beta"})

    client = make_client()
    await asyncio.to_thread(upload_pending)  # anything left from an earlier run
    todo = asyncio.Queue()
    for vid in video_ids:
        todo.put_nowait(vid)
    done = 0
    failures: dict[str, int] = {}
    stop = asyncio.Event()
    backoff = [300.0]
    quota_until = [0.0]
    dl_failures = [0]

    async def worker(w: int) -> None:
        nonlocal done
        while not stop.is_set() and not todo.empty():
            if (wait := quota_until[0] - time.monotonic()) > 0:
                await asyncio.sleep(min(wait, 30.0))
                continue
            if shutil.disk_usage(config.RAW).free < MIN_FREE_GB * 1e9:
                log.warning("less than %.1f GB free; stopping dubs", MIN_FREE_GB)
                stop.set()
                return
            vid = todo.get_nowait()
            try:
                info = await dub_video(client, vid)
            except DubBilling as e:
                log.error("[dub %d] billing problem, stopping all dubbing: %s", w, str(e)[:300])
                stop.set()
                return
            except DubQuota as e:
                todo.put_nowait(vid)
                now = time.monotonic()
                if now >= quota_until[0]:
                    wait = backoff[0]
                    backoff[0] = min(backoff[0] * 2, 3600)
                    quota_until[0] = now + wait
                    log.warning(
                        "[dub %d] quota/rate limited (%s); pausing workers for %.0f s",
                        w,
                        str(e)[:120],
                        wait,
                    )
                continue
            except ytdlp.YtDlpError as e:
                shutil.rmtree(WORK_DIR / vid, ignore_errors=True)
                dl_failures[0] += 1
                log.error("[dub %d] %s download failed (%d in a row): %s", w, vid, dl_failures[0], e)
                if dl_failures[0] >= MAX_CONSECUTIVE_DOWNLOAD_FAILURES:
                    log.warning(
                        "stopping run after %d consecutive download failures "
                        "(check YouTube access / CATALOG_YTDLP_COOKIES)",
                        dl_failures[0],
                    )
                    stop.set()
                    return
                continue
            except Exception:
                failures[vid] = failures.get(vid, 0) + 1
                log.exception("[dub %d] %s failed (attempt %d)", w, vid, failures[vid])
                if failures[vid] < 3:
                    todo.put_nowait(vid)
                else:  # give up on it for this run; don't keep its download around
                    shutil.rmtree(WORK_DIR / vid, ignore_errors=True)
                continue
            dl_failures[0] = 0
            backoff[0] = 300.0
            done += 1
            await asyncio.to_thread(upload_pending)
            log.info("[dub %d] %s dubbed (%d English words for %d Arabic)%s; %d this run", w, vid,
                     info["words_out"], info["words_in"],
                     f" [{info['problem']}]" if info["problem"] else "", done)  # fmt: skip
            if limit and done >= limit:
                stop.set()

    await asyncio.gather(*(worker(w) for w in range(workers)))
    return done
