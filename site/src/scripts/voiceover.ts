// English voice-over: the browser's own text-to-speech reads each transcript segment as the
// video reaches it, while the original audio is turned down underneath (interpreter style).
// The original is only quieted while something is being said: music and silence stay as is.
// Nothing is pre-recorded, so it costs nothing to host; the voice depends on the device.
//
// On iPhone and iPad the original is muted instead: iOS ignores volume changes from web pages,
// and starting speech pauses any other media that is playing sound, which would stop the video.
// A muted video is left alone.

export interface Line {
  start: number;
  end: number;
  text: string;
  speaker: string | null;
  kind: string;
}

/** The parts of the YouTube player the voice-over needs. */
export interface Video {
  getVolume(): number;
  setVolume(volume: number): void;
  getPlaybackRate(): number;
  mute(): void;
  unMute(): void;
  isMuted(): boolean;
}

/** iPhone/iPad (iPadOS reports itself as a Mac with a touch screen). */
export function isIOS(nav: Pick<Navigator, "userAgent" | "maxTouchPoints"> = navigator): boolean {
  return /iPad|iPhone|iPod/.test(nav.userAgent) || (/Macintosh/.test(nav.userAgent) && nav.maxTouchPoints > 1);
}

/** The parts of window.speechSynthesis the voice-over needs (a fake in tests). */
export interface Synth {
  speaking: boolean;
  speak(u: SpeechSynthesisUtterance): void;
  cancel(): void;
  getVoices(): SpeechSynthesisVoice[];
}

export const DUCKED_VOLUME = 15; // original audio level (0-100) while the voice-over plays
const WORDS_PER_SECOND = 2.6; // a typical synthetic voice at rate 1
const MIN_RATE = 0.95;
const MAX_RATE = 1.7;
const MAX_CHUNK = 220; // some engines cut off long utterances, so speak sentence by sentence

/** Speaking rate that fits the line's words into its time slot (within a natural range). */
export function rateFor(line: Line, playbackRate = 1): number {
  const words = line.text.split(/\s+/).filter(Boolean).length;
  const seconds = Math.max(line.end - line.start, 1) / (playbackRate || 1);
  const rate = words / seconds / WORDS_PER_SECOND;
  return Math.min(MAX_RATE, Math.max(MIN_RATE, rate));
}

/** Split text into sentence-sized pieces of at most MAX_CHUNK characters. */
export function chunks(text: string): string[] {
  const sentences = text.match(/[^.!?;:]+[.!?;:]*["”’)\]]*\s*/g) ?? [text];
  const out: string[] = [];
  let cur = "";
  for (const s of sentences) {
    if (cur && (cur + s).length > MAX_CHUNK) {
      out.push(cur.trim());
      cur = "";
    }
    if (s.length > MAX_CHUNK) {
      // A very long sentence: break at commas or spaces.
      for (const part of s.match(new RegExp(`.{1,${MAX_CHUNK}}(\\s|$)`, "g")) ?? [s]) out.push(part.trim());
    } else cur += s;
  }
  if (cur.trim()) out.push(cur.trim());
  return out.filter(Boolean);
}

const PREFERRED = /natural|neural|online|premium|enhanced|google|siri|samantha|aria|jenny|guy/i;

/** English voices, best guess first (the "natural"/network voices sound far better). */
export function englishVoices(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice[] {
  const en = voices.filter((v) => v.lang?.toLowerCase().startsWith("en"));
  const score = (v: SpeechSynthesisVoice) =>
    (PREFERRED.test(v.name) ? 0 : 2) + (v.lang?.toLowerCase().startsWith("en-us") ? 0 : 1);
  return en.sort((a, b) => score(a) - score(b) || a.name.localeCompare(b.name));
}

/** Whether a line gets read out (not music, silence or other non-speech). */
export function isVoiced(line: Line | undefined): line is Line {
  return !!line && line.kind !== "other" && !!line.text.trim();
}

export class VoiceOver {
  enabled = false;
  voice: SpeechSynthesisVoice | null = null;
  private lastIdx = -1; // the segment most recently handed to the speech engine
  private speakingIdx = -1; // the segment whose speech is playing
  private savedVolume: number | null = null;
  private mutedByUs = false;
  private mainSpeaker: string | null;

  constructor(
    private lines: Line[],
    private synth: Synth,
    private makeUtterance: (text: string) => SpeechSynthesisUtterance = (t) => new SpeechSynthesisUtterance(t),
    /** Mute the original instead of turning it down (iOS). */
    private muteOriginal = false,
  ) {
    const counts = new Map<string, number>();
    for (const l of lines) if (l.speaker) counts.set(l.speaker, (counts.get(l.speaker) ?? 0) + l.text.length);
    this.mainSpeaker = [...counts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
  }

  enable(video: Video | null): void {
    this.enabled = true;
    this.lastIdx = -1;
    // Quiet the original before any speech starts (on iOS, speech would pause it otherwise).
    if (video) this.duck(video);
    // Speaking from the click that enabled it unlocks speech on iOS/Safari.
    this.synth.speak(this.makeUtterance(""));
  }

  disable(video: Video | null): void {
    this.enabled = false;
    this.stop();
    if (video) this.restore(video);
  }

  /** Turn the original audio down, or mute it on iOS (once; remembers what to restore). */
  duck(video: Video): void {
    if (!this.enabled) return;
    if (this.muteOriginal) {
      if (!this.mutedByUs && !video.isMuted()) {
        video.mute();
        this.mutedByUs = true;
      }
      return;
    }
    if (this.savedVolume !== null) return;
    this.savedVolume = video.getVolume();
    video.setVolume(Math.min(this.savedVolume, DUCKED_VOLUME));
  }

  restore(video: Video): void {
    if (this.mutedByUs) {
      video.unMute();
      this.mutedByUs = false;
    }
    if (this.savedVolume === null) return;
    video.setVolume(this.savedVolume);
    this.savedVolume = null;
  }

  /** Stop speaking (video paused, seeking, or voice-over turned off). */
  stop(): void {
    this.synth.cancel();
    this.lastIdx = -1;
    this.speakingIdx = -1;
  }

  /** Called regularly while the video plays (not while it buffers) at segment `idx`: speaks
   * the segment when the video reaches it, and keeps the original quiet only while a segment
   * is being said, so music and silence play at full volume. */
  tick(idx: number, video: Video): void {
    if (!this.enabled) return;
    this.reach(idx, video);
    if (isVoiced(this.lines[idx])) this.duck(video);
    else if (!this.synth.speaking) this.restore(video);
  }

  /** The video reached segment `idx`. Speaks it, after the previous segment if that is still
   * finishing; anything older is dropped so the voice never falls more than a segment behind. */
  reach(idx: number, video: Video): void {
    if (!this.enabled || idx === this.lastIdx) return;
    const sequential = idx === this.lastIdx + 1;
    const behind = this.synth.speaking && this.speakingIdx >= 0 && this.speakingIdx < idx - 1;
    if (!sequential || behind) this.synth.cancel();
    this.lastIdx = idx;
    const line = this.lines[idx];
    if (!isVoiced(line)) return;
    this.duck(video); // before speaking: on iOS, speech pauses a video that is playing sound
    const rate = rateFor(line, video.getPlaybackRate());
    const pitch = line.speaker && this.mainSpeaker && line.speaker !== this.mainSpeaker ? 1.2 : 1;
    for (const text of chunks(line.text)) {
      const u = this.makeUtterance(text);
      u.lang = this.voice?.lang ?? "en-US";
      if (this.voice) u.voice = this.voice;
      u.rate = rate;
      u.pitch = pitch;
      u.onstart = () => {
        this.speakingIdx = idx;
      };
      this.synth.speak(u);
    }
  }
}
