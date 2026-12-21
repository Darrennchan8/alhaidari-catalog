import { readdirSync, readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// The voice-over against a stand-in YouTube player and speech engine, so the test can drive
// playback time and see exactly what is spoken. With `ios`, the stand-ins behave like iOS:
// a video can't start itself with sound, and starting speech pauses it unless it is muted.
async function stubPlayerAndSpeech(page: Page, ios: boolean) {
  await page.addInitScript((ios) => {
    const w = window as any;
    w.YT = {
      Player: class {
        t = 0;
        state = -1; // unstarted
        vol = 100;
        muted = false;
        constructor(_el: string, opts: any) {
          w.__yt = this;
          if (opts.playerVars.autoplay && !ios) this.state = 1;
          setTimeout(() => opts.events.onReady(), 0);
        }
        seekTo(s: number) { this.t = s; }
        playVideo() { this.state = 1; }
        getCurrentTime() { return this.t; }
        getPlayerState() { return this.state; }
        getVolume() { return this.vol; }
        setVolume(v: number) { if (!ios) this.vol = v; } // iOS ignores volume changes
        getPlaybackRate() { return 1; }
        mute() { this.muted = true; }
        unMute() { this.muted = false; }
        isMuted() { return this.muted; }
      },
    };
    const synth = {
      speaking: false,
      spoken: [] as { text: string; rate: number }[],
      cancels: 0,
      speak(u: SpeechSynthesisUtterance) {
        if (!u.text) return;
        synth.spoken.push({ text: u.text, rate: u.rate });
        if (ios && w.__yt && !w.__yt.muted) w.__yt.state = 2; // iOS pauses audible media
      },
      cancel() { synth.cancels++; },
      getVoices() { return []; },
      addEventListener() {},
    };
    Object.defineProperty(window, "speechSynthesis", { value: synth, configurable: true });
  }, ios);
}

/** A transcribed video with a non-speech segment (intro music, silence) after some speech. */
function videoWithMusic(): string | undefined {
  const dir = new URL("../../data/site/videos/", import.meta.url);
  for (const f of readdirSync(dir)) {
    const v = JSON.parse(readFileSync(new URL(f, dir), "utf8"));
    const kinds: string[] = (v.segments ?? []).map((s: any) => s.kind);
    if (kinds.filter((k) => k === "speech").length >= 3 && kinds.includes("other")) return v.id;
  }
}

async function openTranscribedVideo(page: Page) {
  await page.goto("/videos/?transcript=1");
  const first = page.locator("#results article a").first();
  test.skip((await first.count()) === 0, "no transcribed videos in this build");
  await first.click();
}

const yt = (page: Page) => page.evaluate(() => (window as any).__yt);
const spokenText = (page: Page) =>
  page.evaluate(() => (window as any).speechSynthesis.spoken.map((u: any) => u.text).join(" "));

async function playThirdSpeechSegment(page: Page): Promise<string> {
  const target = page.locator(".seg[data-kind=speech]").nth(2);
  const start = Number(await target.getAttribute("data-start"));
  await page.evaluate((s) => ((window as any).__yt.t = s + 0.1), start);
  return (await target.locator(".seg-text").textContent())!.trim();
}

test("voice-over reads the segment being played and ducks the original audio", async ({ page }) => {
  await stubPlayerAndSpeech(page, false);
  await openTranscribedVideo(page);
  const toggle = page.locator("#voiceover");
  await expect(toggle).toBeVisible();
  await toggle.check(); // also starts the player
  await expect.poll(async () => (await yt(page))?.vol).toBe(15);

  const text = await playThirdSpeechSegment(page);
  await expect.poll(() => spokenText(page)).toContain(text.slice(0, 40));
  const rates = await page.evaluate(() => (window as any).speechSynthesis.spoken.map((u: any) => u.rate));
  // Utterance rates are stored as 32-bit floats (0.95 reads back as 0.94999998...).
  expect(Math.min(...rates)).toBeGreaterThanOrEqual(0.95 - 1e-6);
  expect(Math.max(...rates)).toBeLessThanOrEqual(1.7 + 1e-6);
  expect((await yt(page)).muted).toBe(false);

  // Pausing stops the speech; turning it off restores the original volume.
  const cancels = await page.evaluate(() => (window as any).speechSynthesis.cancels);
  await page.evaluate(() => ((window as any).__yt.state = 2));
  await expect.poll(() => page.evaluate(() => (window as any).speechSynthesis.cancels)).toBeGreaterThan(cancels);
  await toggle.uncheck();
  await expect.poll(async () => (await yt(page)).vol).toBe(100);
});

test("buffering doesn't restart the voice-over", async ({ page }) => {
  await stubPlayerAndSpeech(page, false);
  await openTranscribedVideo(page);
  await page.locator("#voiceover").check();
  const text = await playThirdSpeechSegment(page);
  await expect.poll(() => spokenText(page)).toContain(text.slice(0, 40));
  const counts = () =>
    page.evaluate(() => {
      const synth = (window as any).speechSynthesis;
      return { cancels: synth.cancels, spoken: synth.spoken.length };
    });
  const before = await counts();
  await page.evaluate(() => ((window as any).__yt.state = 3)); // buffering
  await page.waitForTimeout(1000);
  await page.evaluate(() => ((window as any).__yt.state = 1));
  await page.waitForTimeout(1000);
  expect(await counts()).toEqual(before);
});

test("the original plays at full volume during music and silence", async ({ page }) => {
  const id = videoWithMusic();
  test.skip(!id, "no transcribed video with a non-speech segment in this build");
  await stubPlayerAndSpeech(page, false);
  await page.goto(`/v/${id}/`);
  const music = page.locator(".seg[data-kind=other]").first();
  await page.locator("#voiceover").check();
  await playThirdSpeechSegment(page);
  await expect.poll(async () => (await yt(page)).vol).toBe(15);
  const start = Number(await music.getAttribute("data-start"));
  await page.evaluate((s) => ((window as any).__yt.t = s + 0.1), start);
  await expect.poll(async () => (await yt(page)).vol).toBe(100);
});

test.describe("on iPhone", () => {
  test.use({
    userAgent:
      "Mozilla/5.0 (iPhone; CPU iPhone OS 26_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Mobile/15E148 Safari/604.1",
  });

  test("voice-over mutes the original so speech doesn't pause the video", async ({ page }) => {
    await stubPlayerAndSpeech(page, true);
    await openTranscribedVideo(page);
    // YouTube's player is there from the start, so the first tap plays the video itself.
    await expect(page.locator("#player-poster")).toHaveCount(0);
    expect((await yt(page)).state).toBe(-1);
    await page.evaluate(() => (window as any).__yt.playVideo()); // the user's tap on play
    const toggle = page.locator("#voiceover");
    await toggle.check();
    await expect.poll(async () => (await yt(page))?.muted).toBe(true);

    const text = await playThirdSpeechSegment(page);
    await expect.poll(() => spokenText(page)).toContain(text.slice(0, 40));
    expect((await yt(page)).state).toBe(1); // still playing

    await toggle.uncheck();
    await expect.poll(async () => (await yt(page)).muted).toBe(false);
  });
});
