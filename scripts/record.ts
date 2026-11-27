// Records the demo page playing its own guided tour, in real Chrome on this machine's GPU.
//   pnpm record              writes renders/demo.mp4 (H.264, 1920 x 1080), ten stills (demo-page.png, demo-switch.png, ...), and demo-run.json
//   pnpm record --end 7      seconds the end card is held (default 7)
//   pnpm record --out dir    where the files go (default renders/)
//
// demo-run.json also holds the transcript: the prompt and every token the page wrote in each beat,
// so what the video shows can be read before it is shown to anyone.
//
// It then checks its own take: frames that differ from the one before, per second, in each beat of
// the tour. A beat in which the model is running and that falls far below the others is a page that
// stalled, and the take fails.
//
// The video is a straight recording: the script presses "Play the tour" and does nothing else.
// The title card, the narration, the camera moves, the pointer, and the end card with the
// run's own numbers are all the page's. Frames come from Chrome's own screencast of the page,
// so only the page is captured and nothing else on the screen. The system ffmpeg encodes them.
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const outDir = arg("out", join(root, "renders"));
const endHold = Number(arg("end", "7")) * 1000;
// The page is laid out for 1280 x 720 and scales with the window; at 1.5 device pixels per pixel a frame is 1920 x 1080.
const viewport = { width: 1280, height: 720 };
const WIDTH = 1920;
const HEIGHT = 1080;
// The stills: the beat each is taken in, how far into it, and its name.
const STILLS: { beat: string; ms: number; name: string }[] = [
  { beat: "title", ms: 2500, name: "title" },
  { beat: "baseline", ms: 3000, name: "baseline" },
  { beat: "kv-cache", ms: 2700, name: "switch" },
  { beat: "kv-cache", ms: 7500, name: "number" },
  { beat: "gauge", ms: 3500, name: "gauge" },
  { beat: "precision", ms: 12500, name: "precision" },
  { beat: "speculative-code", ms: 2500, name: "page" },
  { beat: "speculative-code", ms: 8500, name: "speculative-code" },
  { beat: "speculative-prose", ms: 5500, name: "speculative-prose" },
];

// What the end card's small print says about this machine: read here, because a page cannot see it.
const sh = (command: string, args: string[]) => {
  try {
    return execFileSync(command, args, { encoding: "utf8" }).trim();
  } catch {
    return "";
  }
};
const chip = sh("sysctl", ["-n", "machdep.cpu.brand_string"]);
const memory = Number(sh("sysctl", ["-n", "hw.memsize"])) / 2 ** 30;
const gpuCores = /Total Number of Cores: (\d+)/.exec(sh("system_profiler", ["SPDisplaysDataType"]))?.[1];
const power = /Now drawing from '([^']+)'/.exec(sh("pmset", ["-g", "batt"]))?.[1];
const lowPower = /powermode\s+(\d)/.exec(sh("pmset", ["-g"]))?.[1];
// Other work on the machine slows the page, so a recording made under load says so.
const load = Number(/[\d.]+/.exec(sh("sysctl", ["-n", "vm.loadavg"]))?.[0] ?? 0);
const conditions = [
  [chip, gpuCores ? gpuCores + "-core GPU" : "", memory ? memory.toFixed(0) + " GB" : ""].filter(Boolean).join(", "),
  power ? "on " + (power === "AC Power" ? "AC power" : "battery") + (lowPower === undefined ? "" : ", Low Power Mode " + (lowPower === "0" ? "off" : "on")) : "",
  load >= 4 ? "recorded while other jobs kept this Mac's CPU busy (load average " + load.toFixed(0) + "), so every number here is lower than on a quiet machine" : "",
].filter(Boolean).join(" · ");
console.log("Conditions: " + conditions);

// A beat with the model running that shows fewer than this share of the typical beat's distinct frames is a stalled page.
const STALLED_BELOW = 0.5;
// The two cards are still by design.
const STILL_BEATS = ["title", "end"];

interface TourState {
  state: string;
  beat: string;
  results: Record<string, number | null>;
  transcript: { beat: string; parts: { prompt?: string; text: string }[] }[];
}

mkdirSync(outDir, { recursive: true });
const frameDir = mkdtempSync(join(tmpdir(), "gpt2-webgpu-frames-"));
const frames: { file: string; at: number }[] = [];
// Filled in by the take: when the tour began, its beats, and what the run file says.
let started = 0;
let stopped = 0;
const beats: { beat: string; at: number }[] = [];
let run: Record<string, unknown> = {};

try {
  await withPage(
    "?conditions=" + encodeURIComponent(conditions),
    async (page) => {
      const cdp = await page.context().newCDPSession(page);
      cdp.on("Page.screencastFrame", (frame) => {
        const file = join(frameDir, String(frames.length).padStart(6, "0") + ".jpg");
        writeFileSync(file, Buffer.from(frame.data, "base64"));
        frames.push({ file, at: frame.metadata.timestamp ?? Date.now() / 1000 });
        void cdp.send("Page.screencastFrameAck", { sessionId: frame.sessionId });
      });
      await page.waitForFunction(() => document.getElementById("status")!.textContent!.startsWith("Ready"), null, { timeout: 300_000 });
      const userAgent = await page.evaluate(() => navigator.userAgent);
      // Frames are captured at the size the video is encoded at. Capturing more took enough from the machine to slow the model.
      await cdp.send("Page.startScreencast", { format: "jpeg", quality: 85, maxWidth: WIDTH, maxHeight: HEIGHT, everyNthFrame: 1 });
      await page.waitForTimeout(400);
      await page.locator("#tour").click();
      started = Date.now();
      let state: TourState = { state: "playing", beat: "", results: {}, transcript: [] };
      const taken = new Set<string>();
      while (state.state === "playing" || state.state === "idle") {
        state = await page.evaluate(() => (window as unknown as { __tour: TourState }).__tour);
        const now = Date.now() - started;
        if (state.beat !== (beats.at(-1)?.beat ?? "")) {
          beats.push({ beat: state.beat, at: now / 1000 });
          console.log((now / 1000).toFixed(1).padStart(6) + " s  " + state.beat);
        }
        const due = STILLS.find((still) => still.beat === state.beat && !taken.has(still.name) && now - beats[beats.length - 1].at * 1000 >= still.ms);
        if (due) {
          taken.add(due.name);
          await page.screenshot({ path: join(outDir, "demo-" + due.name + ".png") });
        }
        if (now > 240_000) throw new Error("The tour did not finish in four minutes.");
        await page.waitForTimeout(100);
      }
      if (state.state !== "done") throw new Error("The tour ended as " + state.state + ".");
      await page.waitForTimeout(2500);
      await page.screenshot({ path: join(outDir, "demo-end.png") });
      await page.waitForTimeout(Math.max(0, endHold - 2500));
      await cdp.send("Page.stopScreencast");
      stopped = Date.now() / 1000;
      run = { userAgent, recordedAt: new Date().toISOString(), conditions, viewport, tokensPerSecond: state.results, beats, transcript: state.transcript };
      for (const [name, value] of Object.entries(state.results)) console.log(name.padEnd(14) + (value === null ? "–" : value.toFixed(value < 10 ? 2 : 1)));
    },
    { viewport, deviceScaleFactor: WIDTH / viewport.width, headed: true },
  );

  // Chrome only sends a frame when the page changes, so each frame is held until the next one, and the last until the recording stopped.
  const list = frames.map((f, i) => "file '" + f.file + "'\nduration " + Math.max(0.001, (frames[i + 1]?.at ?? Math.max(stopped, f.at + 0.5)) - f.at).toFixed(4));
  list.push("file '" + frames[frames.length - 1].file + "'");
  writeFileSync(join(frameDir, "list.txt"), list.join("\n"));
  const out = join(outDir, "demo.mp4");
  execFileSync(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"), "-vf", "fps=30,scale=" + WIDTH + ":" + HEIGHT + ":flags=lanczos:in_range=pc:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", out],
    { stdio: "inherit" },
  );

  // How smooth the take is. ffmpeg's mpdecimate drops every frame that repeats the one before; what is left is counted by beat.
  const shown = spawnSync("ffmpeg", ["-hide_banner", "-i", out, "-vf", "mpdecimate,showinfo", "-f", "null", "-"], { encoding: "utf8", maxBuffer: 256 * 2 ** 20 });
  const distinct = [...shown.stderr.matchAll(/pts_time:([\d.]+)/g)].map((match) => Number(match[1]));
  const length = Number(/Duration: (\d+):(\d+):([\d.]+)/.exec(shown.stderr)?.slice(1).reduce((total, part) => total * 60 + Number(part), 0) ?? 0);
  // The video starts at the first captured frame, a moment before the tour does.
  const lead = started / 1000 - frames[0].at;
  const smoothness = beats.map(({ beat, at }, i) => {
    const from = lead + at;
    const to = i + 1 < beats.length ? lead + beats[i + 1].at : length;
    return { beat, seconds: to - from, distinctPerSecond: distinct.filter((time) => time >= from && time < to).length / (to - from) };
  });
  const moving = smoothness.filter((s) => !STILL_BEATS.includes(s.beat)).map((s) => s.distinctPerSecond).sort((a, b) => a - b);
  const typical = moving[Math.floor(moving.length / 2)] ?? 0;
  const stalled = smoothness.filter((s) => !STILL_BEATS.includes(s.beat) && s.distinctPerSecond < STALLED_BELOW * typical);
  console.log("\nDistinct frames per second by beat (the video has 30; the two cards are still):");
  for (const s of smoothness) console.log("  " + s.beat.padEnd(18) + s.distinctPerSecond.toFixed(1).padStart(5) + "   over " + s.seconds.toFixed(1) + " s" + (stalled.includes(s) ? "   STALLED" : ""));
  writeFileSync(join(outDir, "demo-run.json"), JSON.stringify({ ...run, smoothness: smoothness.map((s) => ({ beat: s.beat, seconds: Number(s.seconds.toFixed(2)), distinctPerSecond: Number(s.distinctPerSecond.toFixed(1)) })) }, null, 1));
  console.log("Wrote " + out + " (" + frames.length + " frames captured) and its stills and run file in " + outDir);
  if (stalled.length > 0) {
    console.error("FAILED TAKE: " + stalled.map((s) => s.beat).join(", ") + " showed fewer than " + STALLED_BELOW * 100 + "% of the typical beat's " + typical.toFixed(1) + " distinct frames per second. The page stalled; do not use this video.");
    process.exitCode = 1;
  }
} finally {
  rmSync(frameDir, { recursive: true, force: true });
}
