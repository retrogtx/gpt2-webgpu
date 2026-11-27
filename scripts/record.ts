// Records the demo page in real Chrome.
//   pnpm record                       the headline: one generation that starts on the naive baseline with a long
//                                     prompt and has each optimization switched on while the text streams, in the
//                                     order the project built them, ending on speculative decoding; then that last
//                                     switch again on a text that repeats itself, where it pays
//   pnpm record --scene speculation   speculative decoding alone: flipped on mid-stream on code, then on prose
//   pnpm record --hold 6              seconds each setting is held (default 9; the first is held a little longer)
//
// The headline writes renders/demo.mp4 (H.264), demo-baseline.png, demo-everything-on.png,
// demo-speculation-prose.png, demo-speculation-code.png, and demo-run.json (what the page
// measured between each switch). The other scene writes speculation.mp4, speculation-code.png,
// speculation-prose.png, and speculation-run.json.
//
// Frames come from Chrome's own screencast of the page, so only the page is captured and
// nothing else on the screen. The system ffmpeg encodes them.
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Page } from "playwright-core";
import { WORKLOADS } from "../src/bench/workloads.ts";
import { root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const scene = arg("scene", "headline");
if (scene !== "headline" && scene !== "speculation") throw new Error("Unknown --scene " + scene + "; use headline or speculation");
// The default prompt is about 410 tokens: long enough that the baseline, which reruns the whole text for every token, is visibly slow.
const prompt = arg("prompt", readFileSync(join(root, "scripts", "record-prompt.txt"), "utf8").trim());
const hold = Number(arg("hold", "9")) * 1000;
const seed = arg("seed", "1");
// At 0.8 GPT-2 small falls into repeating one sentence within a few thousand tokens; at 1.0 with top-k 40 it does not.
const temperature = arg("temperature", "1");
const outDir = arg("out", join(root, "renders"));
const viewport = { width: 1280, height: 1040 };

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
  { name: "speculative decoding", flip: (page) => page.locator("#speculate").check(), ms: hold },
];

interface PageRun {
  samples: { t: number; rate: number }[];
  marks: { t: number; label: string }[];
  speculation: { passes: number; tokens: number; drafted: number; accepted: number };
  ids: number[];
}
const text = (page: Page, id: string) => page.locator("#" + id).textContent();
const sorted = (values: number[]) => [...values].sort((a, b) => a - b);
const speculationTiles = async (page: Page) => ({ accepted: await text(page, "spec-accept"), acceptedOf: await text(page, "spec-accept-label"), tokensPerPass: await text(page, "spec-per-pass"), speedup: await text(page, "spec-speedup"), speedupOver: await text(page, "spec-speedup-label") });

/** The length and sampling fields live in a closed panel; this opens it, fills them, and closes it. */
async function setSampling(page: Page, fields: { tokens?: string; temperature: string; seed: string }) {
  await page.locator("summary", { hasText: "Sampling" }).click();
  if (fields.tokens) await page.locator("#max-tokens").fill(fields.tokens);
  await page.locator("#temperature").fill(fields.temperature);
  await page.locator("#seed").fill(fields.seed);
  await page.locator("summary", { hasText: "Sampling" }).click();
}

/**
 * One generation with everything on that starts without speculative decoding and has it
 * switched on while the text streams. Leaves the finished text on the page for a moment.
 */
async function speculationAct(page: Page, name: string, shot: string, temperature?: number) {
  const workload = { ...WORKLOADS.find((w) => w.name === name)! };
  if (temperature !== undefined) workload.temperature = temperature;
  await setSampling(page, { temperature: String(workload.temperature), seed: String(workload.seed) });
  await page.locator("#prompt").fill(workload.prompt);
  await page.locator("#prompt").evaluate((box: HTMLTextAreaElement) => (box.scrollTop = 0));
  await page.locator("#speculate").uncheck();
  await page.waitForTimeout(1500);
  await page.locator("#generate").click();
  await page.waitForTimeout(6000);
  await page.locator("#speculate").check();
  await page.waitForTimeout(hold - 1200);
  const tiles = await speculationTiles(page);
  await page.screenshot({ path: join(outDir, shot) });
  await page.waitForTimeout(1200);
  const run = await page.evaluate(() => {
    const live = (window as unknown as { __run: PageRun }).__run;
    return { samples: live.samples, marks: live.marks, speculation: live.speculation, tokens: live.ids.length };
  });
  await page.locator("#stop").click();
  await page.waitForTimeout(3500);
  const at = run.marks[0].t;
  const off = sorted(run.samples.filter((sample) => sample.t < at).map((sample) => sample.rate));
  const on = sorted(run.samples.filter((sample) => sample.t >= at).map((sample) => sample.rate));
  const reading = { workload: name, prompt: workload.prompt, temperature: workload.temperature, topK: workload.topK, seed: workload.seed, medianRateOff: off[off.length >> 1], medianRateOn: on[on.length >> 1], tokens: run.tokens, whileOn: run.speculation, tiles, status: await text(page, "status") };
  console.log(("speculative decoding on " + name).padEnd(34) + " off " + reading.medianRateOff.toFixed(0) + " -> on " + reading.medianRateOn.toFixed(0) + " tokens/sec; " + run.speculation.accepted + " of " + run.speculation.drafted + " draft tokens accepted, " + (run.speculation.tokens / run.speculation.passes).toFixed(2) + " tokens per pass; the page showed " + tiles.accepted + ", " + tiles.tokensPerPass + ", " + tiles.speedup);
  return reading;
}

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
      const userAgent = await page.evaluate(() => navigator.userAgent);
      // Frames are captured at the size the video is encoded at. Capturing more (full 2x frames at a higher JPEG quality) took enough from the machine to slow the model.
      const startScreencast = () => cdp.send("Page.startScreencast", { format: "jpeg", quality: 80, maxWidth: 1920, maxHeight: 1560, everyNthFrame: 1 });

      if (scene === "speculation") {
        await setSampling(page, { tokens: "100000", temperature: "0.8", seed });
        await page.locator("#preset-all").click();
        await page.locator("#speculate").uncheck();
        await startScreencast();
        await page.waitForTimeout(2000);
        // The prose is sampled at temperature 1.0 here, not the workload's 0.8. Over the thousands of tokens of a
        // recording, 0.8 lets GPT-2 small fall into repeating itself, and the act would show that and not prose.
        const acts = [await speculationAct(page, "code-sampled", "speculation-code.png"), await speculationAct(page, "prose", "speculation-prose.png", 1)];
        await cdp.send("Page.stopScreencast");
        writeFileSync(join(outDir, "speculation-run.json"), JSON.stringify({ userAgent, recordedAt: new Date().toISOString(), acts }, null, 1));
        return;
      }

      // The length and sampling fields are set before the recording starts; the video opens on the page as a visitor finds it.
      await setSampling(page, { tokens: "100000", temperature, seed });
      await page.locator("#prompt").fill(prompt);
      await page.locator("#prompt").evaluate((box: HTMLTextAreaElement) => (box.scrollTop = 0));
      await page.locator("#preset-baseline").click();
      await startScreencast();
      await page.waitForTimeout(3000);

      const readings: Record<string, string | null>[] = [];
      for (const [index, step] of steps.entries()) {
        await step.flip(page);
        await page.waitForTimeout(step.ms - 1200);
        readings.push({ step: step.name, rate: await text(page, "rate"), gauge: await text(page, "gauge-value"), gaugeShare: await text(page, "gauge-share"), prefill: await text(page, "prefill"), prefillOf: await text(page, "prefill-label"), caption: await text(page, "gauge-caption") });
        if (index === 0) await page.screenshot({ path: join(outDir, "demo-baseline.png") });
        if (step.name === "int8-mixed weights") await page.screenshot({ path: join(outDir, "demo-everything-on.png") });
        if (step.name === "speculative decoding") await page.screenshot({ path: join(outDir, "demo-speculation-prose.png") });
        await page.waitForTimeout(1200);
      }
      const tiles = await speculationTiles(page);
      const run = await page.evaluate(() => {
        const live = (window as unknown as { __run: PageRun }).__run;
        // How much of the text repeats itself: the share of tokens, in each 2,000, equal to the
        // token that followed the most recent earlier occurrence of the three tokens before them.
        const seen = new Map<string, number>();
        const hits: number[] = [];
        const ids = live.ids;
        for (let i = 3; i < ids.length; i++) {
          const key = ids[i - 3] + "," + ids[i - 2] + "," + ids[i - 1];
          const at = seen.get(key);
          const block = Math.floor(i / 2000);
          hits[block] = (hits[block] ?? 0) + (at !== undefined && ids[at] === ids[i] ? 1 : 0);
          seen.set(key, i);
        }
        const repeatedPercent = hits.map((count, block) => Math.round((count / Math.min(2000, ids.length - block * 2000)) * 100));
        return { samples: live.samples, marks: live.marks, speculation: live.speculation, tokens: ids.length, repeatedPercent, lastText: document.querySelector("#output")!.textContent!.slice(-400) };
      });
      await page.locator("#stop").click();
      await page.waitForTimeout(3000);

      // Tokens/sec between one switch and the next: the median of the page's ten-a-second samples.
      const edges = [0, ...run.marks.map((mark) => mark.t), Infinity];
      for (const [index, reading] of readings.entries()) {
        const rates = sorted(run.samples.filter((sample) => sample.t >= edges[index] && sample.t < edges[index + 1]).map((sample) => sample.rate));
        reading.medianRate = rates.length ? rates[rates.length >> 1].toFixed(1) : null;
        reading.minRate = rates.length ? rates[0].toFixed(1) : null;
        reading.maxRate = rates.length ? rates[rates.length - 1].toFixed(1) : null;
        console.log(reading.step!.padEnd(30) + " median " + String(reading.medianRate).padStart(6) + " tokens/sec (" + reading.minRate + " to " + reading.maxRate + "), matmuls " + reading.gauge + ", " + reading.gaugeShare + ", last prefill " + reading.prefill + " (" + reading.prefillOf + ")");
      }
      console.log("speculative decoding on the prose: " + run.speculation.accepted + " of " + run.speculation.drafted + " draft tokens accepted, " + (run.speculation.tokens / run.speculation.passes).toFixed(2) + " tokens per pass; the page showed " + tiles.accepted + ", " + tiles.tokensPerPass + ", " + tiles.speedup);
      console.log("tokens repeating earlier text, % of each 2,000: " + run.repeatedPercent.join(" "));
      const status = await text(page, "status");
      console.log(status);
      // The same switch on a text that repeats itself.
      const code = await speculationAct(page, "code-sampled", "demo-speculation-code.png");
      await cdp.send("Page.stopScreencast");
      writeFileSync(join(outDir, "demo-run.json"), JSON.stringify({ userAgent, recordedAt: new Date().toISOString(), promptCharacters: prompt.length, temperature, seed, status, tokens: run.tokens, steps: readings, marks: run.marks, speculationOnProse: { whileOn: run.speculation, tiles }, repeatedPercentPer2000Tokens: run.repeatedPercent, lastText: run.lastText, speculationOnCode: code }, null, 1));
    },
    { viewport, deviceScaleFactor: 2, headed: true },
  );

  // Chrome only sends a frame when the page changes, so each frame is held until the next one.
  const list = frames.map((f, i) => "file '" + f.file + "'\nduration " + Math.max(0.001, (frames[i + 1]?.at ?? f.at + 0.5) - f.at).toFixed(4));
  list.push("file '" + frames[frames.length - 1].file + "'");
  writeFileSync(join(frameDir, "list.txt"), list.join("\n"));
  const out = join(outDir, scene === "headline" ? "demo.mp4" : "speculation.mp4");
  execFileSync(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"), "-vf", "fps=30,scale=1920:-2:flags=lanczos:in_range=pc:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", out],
    { stdio: "inherit" },
  );
  console.log("Wrote " + out + " (" + frames.length + " frames captured) and its screenshots and run file in " + outDir);
} finally {
  rmSync(frameDir, { recursive: true, force: true });
}
