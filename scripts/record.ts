// Records the generate page in real Chrome: the same prompt and seed generated three times
// with the KV cache and every fast kernel on, the weights stored as fp32, then fp16, then
// int8. The decode tokens/sec of each run stays on the page, and so does its text, marked
// from the first token that differs from the fp32 run. Writes renders/demo.mp4 (H.264) and renders/demo.png.
//   pnpm record            visible Chrome window (the default here, unlike the other scripts)
//   pnpm record --prompt "Once upon a time" --tokens 120 --seed 3
//
// Frames come from Chrome's own screencast of the page, so only the page is captured and
// nothing else on the screen. The system ffmpeg encodes them.
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf(`--${name}`);
  return at === -1 ? fallback : process.argv[at + 1];
};
// The default prompt is about 450 tokens, long enough for the prefill time to be visible.
const prompt = arg("prompt", readFileSync(join(root, "scripts", "record-prompt.txt"), "utf8").trim());
const tokens = arg("tokens", "200");
// How the weights are stored for each run in turn.
const runs = arg("precisions", "fp32,fp16,int8").split(",");
const seed = arg("seed", "1");
const outDir = arg("out", join(root, "renders"));
const viewport = { width: 1280, height: 1000 };

mkdirSync(outDir, { recursive: true });
const frameDir = mkdtempSync(join(tmpdir(), "gpt2-webgpu-frames-"));
const frames: { file: string; at: number }[] = [];

try {
  await withPage(
    "",
    async (page) => {
      const cdp = await page.context().newCDPSession(page);
      cdp.on("Page.screencastFrame", (frame) => {
        const file = join(frameDir, `${String(frames.length).padStart(6, "0")}.jpg`);
        writeFileSync(file, Buffer.from(frame.data, "base64"));
        frames.push({ file, at: frame.metadata.timestamp ?? Date.now() / 1000 });
        void cdp.send("Page.screencastFrameAck", { sessionId: frame.sessionId });
      });
      await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, everyNthFrame: 1 });

      await page.getByText("Ready.", { exact: false }).waitFor({ timeout: 120_000 });
      await page.waitForTimeout(1200);
      // A short prompt is typed; a long one is pasted, so the video is not mostly typing.
      await page.locator("#prompt").fill("");
      if (prompt.length < 200) await page.locator("#prompt").pressSequentially(prompt, { delay: 45 });
      else await page.locator("#prompt").fill(prompt);
      await page.locator("#max-tokens").fill(tokens);
      await page.locator("#seed").fill(seed);
      await page.locator("#logits").selectOption("last");
      await page.locator("#kv-cache").check();
      await page.locator("#matmul").selectOption("blocked");
      await page.locator("#matvec").selectOption("split");
      await page.locator("#others").check();
      await page.waitForTimeout(1000);
      for (const [index, precision] of runs.entries()) {
        // The controls are on screen while the precision is chosen, then the readout, the list of runs, and the text.
        await page.locator("#prompt").scrollIntoViewIfNeeded();
        await page.waitForTimeout(600);
        await page.locator("#precision").selectOption(precision);
        await page.waitForTimeout(1500);
        await page.locator("#generate").click();
        await page.evaluate(() => document.querySelector(".controls")!.scrollIntoView({ block: "start" }));
        await page.locator("#history li").nth(index).waitFor({ timeout: 600_000 });
        await page.waitForTimeout(2500);
      }
      await page.evaluate(() => document.querySelector(".readout")!.scrollIntoView({ block: "start" }));
      await page.waitForTimeout(3000);
      await page.screenshot({ path: join(outDir, "demo.png") });
      for (const line of await page.locator("#history li").allTextContents()) console.log(line);
      console.log(`Generated: ${JSON.stringify(await page.locator("#generated").textContent())}`);
      await cdp.send("Page.stopScreencast");
    },
    { viewport, deviceScaleFactor: 2, headed: true },
  );

  // Chrome only sends a frame when the page changes, so each frame is held until the next one.
  const list = frames.map((f, i) => `file '${f.file}'\nduration ${Math.max(0.001, (frames[i + 1]?.at ?? f.at + 0.5) - f.at).toFixed(4)}`);
  list.push(`file '${frames[frames.length - 1].file}'`);
  writeFileSync(join(frameDir, "list.txt"), list.join("\n"));
  const out = join(outDir, "demo.mp4");
  execFileSync(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"), "-vf", "fps=30,scale=1920:-2:flags=lanczos:in_range=pc:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", out],
    { stdio: "inherit" },
  );
  console.log(`Wrote ${out} (${frames.length} frames captured) and ${join(outDir, "demo.png")}`);
} finally {
  rmSync(frameDir, { recursive: true, force: true });
}
