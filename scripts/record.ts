// Records the demo page in real Chrome: one generation that starts on the naive baseline with
// a long prompt, then has each optimization switched on while the text streams, in the order
// the project built them, ending on the weight precision. Writes renders/demo.mp4 (H.264),
// renders/demo-baseline.png and renders/demo-everything-on.png (the page in those two
// states), and renders/demo-run.json (what the page measured between each switch).
//   pnpm record            visible Chrome window (the default here, unlike the other scripts)
//   pnpm record --hold 6   seconds each setting is held (default 9; the first is held a little longer)
//
// Frames come from Chrome's own screencast of the page, so only the page is captured and
// nothing else on the screen. The system ffmpeg encodes them.
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Page } from "playwright-core";
import { root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
// The default prompt is about 410 tokens: long enough that the baseline, which reruns the whole text for every token, is visibly slow.
const prompt = arg("prompt", readFileSync(join(root, "scripts", "record-prompt.txt"), "utf8").trim());
const hold = Number(arg("hold", "9")) * 1000;
const seed = arg("seed", "1");
const temperature = arg("temperature", "0.8");
const outDir = arg("out", join(root, "renders"));
const viewport = { width: 1280, height: 1000 };

// Each step: what the log calls it, the switch it flips, and how long the result is held.
const steps: { name: string; flip: (page: Page) => Promise<unknown>; ms: number }[] = [
  { name: "naive baseline", flip: (page) => page.locator("#generate").click(), ms: hold + 2000 },
  { name: "last-position logits", flip: (page) => page.locator("#logits-last").check(), ms: hold - 2000 },
  { name: "KV cache", flip: (page) => page.locator("#kv-cache").check(), ms: hold },
  { name: "prompt matmul: blocked", flip: (page) => page.locator("#matmul button[data-value=blocked]").click(), ms: hold - 3000 },
  { name: "token matmul: split", flip: (page) => page.locator("#matvec button[data-value=split]").click(), ms: hold },
  { name: "fast layernorm and attention", flip: (page) => page.locator("#others").check(), ms: hold },
  { name: "fp16 weights", flip: (page) => page.locator("#precision button[data-value=fp16]").click(), ms: hold },
  { name: "int8 weights", flip: (page) => page.locator("#precision button[data-value=int8]").click(), ms: hold },
  { name: "int8-mixed weights", flip: (page) => page.locator("#precision button[data-value=int8-mixed]").click(), ms: hold },
];

interface PageRun {
  samples: { t: number; rate: number }[];
  marks: { t: number; label: string }[];
}
const text = (page: Page, id: string) => page.locator("#" + id).textContent();

mkdirSync(outDir, { recursive: true });
const frameDir = mkdtempSync(join(tmpdir(), "gpt2-webgpu-frames-"));
const frames: { file: string; at: number }[] = [];

try {
  await withPage(
    "",
    async (page) => {
      const cdp = await page.context().newCDPSession(page);
      cdp.on("Page.screencastFrame", (frame) => {
        const file = join(frameDir, String(frames.length).padStart(6, "0") + ".jpg");
        writeFileSync(file, Buffer.from(frame.data, "base64"));
        frames.push({ file, at: frame.metadata.timestamp ?? Date.now() / 1000 });
        void cdp.send("Page.screencastFrameAck", { sessionId: frame.sessionId });
      });
      await page.getByText("Ready.", { exact: false }).waitFor({ timeout: 300_000 });
      // The length and sampling fields are set before the recording starts; the video opens on the page as a visitor finds it.
      await page.locator("summary", { hasText: "Sampling" }).click();
      await page.locator("#max-tokens").fill("100000");
      await page.locator("#temperature").fill(temperature);
      await page.locator("#seed").fill(seed);
      await page.locator("summary", { hasText: "Sampling" }).click();
      await page.locator("#prompt").fill(prompt);
      await page.locator("#prompt").evaluate((box: HTMLTextAreaElement) => (box.scrollTop = 0));
      await page.locator("#preset-baseline").click();
      // Frames are captured at the size the video is encoded at. Capturing more (full 2x frames at a higher JPEG quality) took enough from the machine to slow the model.
      await cdp.send("Page.startScreencast", { format: "jpeg", quality: 80, maxWidth: 1920, maxHeight: 1500, everyNthFrame: 1 });
      await page.waitForTimeout(3000);

      const readings: Record<string, string | null>[] = [];
      for (const [index, step] of steps.entries()) {
        await step.flip(page);
        await page.waitForTimeout(step.ms - 1200);
        readings.push({ step: step.name, rate: await text(page, "rate"), gauge: await text(page, "gauge-value"), gaugeShare: await text(page, "gauge-share"), prefill: await text(page, "prefill"), prefillOf: await text(page, "prefill-label"), caption: await text(page, "gauge-caption") });
        if (index === 0) await page.screenshot({ path: join(outDir, "demo-baseline.png") });
        if (index === steps.length - 1) await page.screenshot({ path: join(outDir, "demo-everything-on.png") });
        await page.waitForTimeout(1200);
      }
      const run = await page.evaluate(() => {
        const live = (window as unknown as { __run: PageRun }).__run;
        return { samples: live.samples, marks: live.marks };
      });
      await page.locator("#stop").click();
      await page.waitForTimeout(3000);
      await cdp.send("Page.stopScreencast");

      // Tokens/sec between one switch and the next: the median of the page's ten-a-second samples.
      const edges = [0, ...run.marks.map((mark) => mark.t), Infinity];
      for (const [index, reading] of readings.entries()) {
        const rates = run.samples.filter((sample) => sample.t >= edges[index] && sample.t < edges[index + 1]).map((sample) => sample.rate).sort((a, b) => a - b);
        reading.medianRate = rates.length ? rates[rates.length >> 1].toFixed(1) : null;
        reading.minRate = rates.length ? rates[0].toFixed(1) : null;
        reading.maxRate = rates.length ? rates[rates.length - 1].toFixed(1) : null;
        console.log(reading.step!.padEnd(30) + " median " + String(reading.medianRate).padStart(6) + " tokens/sec (" + reading.minRate + " to " + reading.maxRate + "), matmuls " + reading.gauge + ", " + reading.gaugeShare + ", last prefill " + reading.prefill + " (" + reading.prefillOf + ")");
      }
      const status = await text(page, "status");
      console.log(status);
      writeFileSync(join(outDir, "demo-run.json"), JSON.stringify({ userAgent: await page.evaluate(() => navigator.userAgent), recordedAt: new Date().toISOString(), promptCharacters: prompt.length, temperature, seed, status, steps: readings, marks: run.marks }, null, 2));
    },
    { viewport, deviceScaleFactor: 2, headed: true },
  );

  // Chrome only sends a frame when the page changes, so each frame is held until the next one.
  const list = frames.map((f, i) => "file '" + f.file + "'\nduration " + Math.max(0.001, (frames[i + 1]?.at ?? f.at + 0.5) - f.at).toFixed(4));
  list.push("file '" + frames[frames.length - 1].file + "'");
  writeFileSync(join(frameDir, "list.txt"), list.join("\n"));
  const out = join(outDir, "demo.mp4");
  execFileSync(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"), "-vf", "fps=30,scale=1920:-2:flags=lanczos:in_range=pc:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", out],
    { stdio: "inherit" },
  );
  console.log("Wrote " + out + " (" + frames.length + " frames captured), demo-baseline.png, demo-everything-on.png, and demo-run.json in " + outDir);
} finally {
  rmSync(frameDir, { recursive: true, force: true });
}
