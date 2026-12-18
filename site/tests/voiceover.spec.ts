import { expect, test } from "@playwright/test";

// The voice-over against a stand-in YouTube player and speech engine, so the test can drive
// playback time and see exactly what is spoken.
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    const w = window as any;
    w.YT = {
      Player: class {
        t = 0;
        state = 1; // autoplay
        vol = 100;
        constructor(_el: string, opts: any) {
          w.__yt = this;
          setTimeout(() => opts.events.onReady(), 0);
        }
        seekTo(s: number) { this.t = s; }
        playVideo() { this.state = 1; }
        getCurrentTime() { return this.t; }
        getPlayerState() { return this.state; }
        getVolume() { return this.vol; }
        setVolume(v: number) { this.vol = v; }
        getPlaybackRate() { return 1; }
      },
    };
    const synth = {
      speaking: false,
      spoken: [] as { text: string; rate: number }[],
      cancels: 0,
      speak(u: SpeechSynthesisUtterance) { if (u.text) synth.spoken.push({ text: u.text, rate: u.rate }); },
      cancel() { synth.cancels++; },
      getVoices() { return []; },
      addEventListener() {},
    };
    Object.defineProperty(window, "speechSynthesis", { value: synth, configurable: true });
  });
});

test("voice-over reads the segment being played and ducks the original audio", async ({ page }) => {
  await page.goto("/videos/?transcript=1");
  const first = page.locator("#results article a").first();
  test.skip((await first.count()) === 0, "no transcribed videos in this build");
  await first.click();

  const toggle = page.locator("#voiceover");
  await expect(toggle).toBeVisible();
  await toggle.check(); // also starts the player
  await expect.poll(() => page.evaluate(() => (window as any).__yt?.vol)).toBe(15);

  // Jump to the third speech segment and expect its text to be spoken.
  const target = page.locator(".seg[data-kind=speech]").nth(2);
  const start = Number(await target.getAttribute("data-start"));
  const text = (await target.locator(".seg-text").textContent())!.trim();
  await page.evaluate((s) => ((window as any).__yt.t = s + 0.1), start);
  await expect
    .poll(() => page.evaluate(() => (window as any).speechSynthesis.spoken.map((u: any) => u.text).join(" ")))
    .toContain(text.slice(0, 40));
  const rates = await page.evaluate(() => (window as any).speechSynthesis.spoken.map((u: any) => u.rate));
  expect(Math.min(...rates)).toBeGreaterThanOrEqual(0.95);
  expect(Math.max(...rates)).toBeLessThanOrEqual(1.7);

  // Pausing stops the speech; turning it off restores the original volume.
  const cancels = await page.evaluate(() => (window as any).speechSynthesis.cancels);
  await page.evaluate(() => ((window as any).__yt.state = 2));
  await expect.poll(() => page.evaluate(() => (window as any).speechSynthesis.cancels)).toBeGreaterThan(cancels);
  await toggle.uncheck();
  await expect.poll(() => page.evaluate(() => (window as any).__yt.vol)).toBe(100);
});
