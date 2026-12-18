import { expect, test, type Page } from "@playwright/test";

// The voice-over against a stand-in YouTube player and speech engine, so the test can drive
// playback time and see exactly what is spoken. With `ios`, the stand-ins behave like iOS:
// starting speech pauses the video unless it is muted.
async function stubPlayerAndSpeech(page: Page, ios: boolean) {
  await page.addInitScript((ios) => {
    const w = window as any;
    w.YT = {
      Player: class {
        t = 0;
        state = 1; // autoplay
        vol = 100;
        muted = false;
        constructor(_el: string, opts: any) {
          w.__yt = this;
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
  expect(Math.min(...rates)).toBeGreaterThanOrEqual(0.95);
  expect(Math.max(...rates)).toBeLessThanOrEqual(1.7);
  expect((await yt(page)).muted).toBe(false);

  // Pausing stops the speech; turning it off restores the original volume.
  const cancels = await page.evaluate(() => (window as any).speechSynthesis.cancels);
  await page.evaluate(() => ((window as any).__yt.state = 2));
  await expect.poll(() => page.evaluate(() => (window as any).speechSynthesis.cancels)).toBeGreaterThan(cancels);
  await toggle.uncheck();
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
