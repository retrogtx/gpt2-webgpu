// Adds the comparison with other engines to the demo video: a card after the tour's end card, drawn from
// the runs pnpm versus saved in docs/comparison/results.json.
//   pnpm versus:video                                    renders/demo.mp4 -> renders/demo-versus.mp4 (silent), demo-versus.png, demo-versus-run.json
//   pnpm versus:video --video a.mp4 --out b.mp4          other files
//   pnpm versus:video --in bench-results/versus-try.json another results file
//   pnpm versus:video --hold 9                           seconds the tour's end card stays before the comparison (default 9)
//   pnpm score --video renders/demo-versus.mp4 --track audio/first-light-particles.wav      then the music
//
// The card shows every like-for-like 32-bit configuration, fastest first: 32 bits is the one precision every
// engine was measured at. Every number and name on it is read from the results file, and its sentences are
// checked against those numbers before anything is drawn, so a results file that no longer supports a
// sentence stops the script.
//
// The take is not re-encoded. Its frames are copied up to the last keyframe before the comparison begins;
// the rest of the end card, the cross-fade, and the card are encoded with the recorder's settings and joined on.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, extname, join, relative } from "node:path";
import { chromium } from "playwright-core";
import { root } from "./chrome.ts";
import type { VersusResults } from "./versus.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const video = arg("video", join(root, "renders", "demo.mp4"));
const out = arg("out", join(dirname(video), basename(video, extname(video)) + "-versus.mp4"));
const input = join(root, arg("in", "docs/comparison/results.json"));
const hold = Number(arg("hold", "9"));
const results: VersusResults = JSON.parse(readFileSync(input, "utf8"));
const FPS = 30;
const WIDTH = 1920;
const HEIGHT = 1080;
// Seconds: the cross-fade out of the end card, when the card has stopped moving, and the card's whole length.
const FADE = 0.6;
const SETTLED = 6.6;
const LENGTH = 15;

// The decode rate pnpm versus:chart reports: the median over a configuration's runs of the tokens after the first, per second.
const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const [short, long] = results.prompts;
const runsOf = (config: string, prompt: string) => results.runs.filter((r) => r.config === config && r.prompt === prompt);
const rate = (config: string) => median(runsOf(config, short.name).map((r) => (r.tokenMs.length - 1) / ((r.tokenMs.at(-1)! - r.tokenMs[0]) / 1000)));
const bits = (precision: string) => (/32/.test(precision) ? 32 : /16/.test(precision) ? 16 : 8);
const measured = results.configs.filter((c) => !c.name.endsWith("naive") && !c.name.endsWith("speculative")).map((config) => ({ config, rate: rate(config.name) }));
const rows = measured.filter((row) => bits(row.config.precision) === 32).sort((a, b) => b.rate - a.rate);
const mine = rows.find((row) => row.config.engine === "ours")!;
const ahead = rows.filter((row) => row.rate > mine.rate);
const behind = rows.filter((row) => row.rate < mine.rate);
const names = (list: typeof rows) => [...new Set(list.map((row) => row.config.label))];
const listed = (items: string[]) => (items.length > 1 ? items.slice(0, -1).join(", ") + " and " + items.at(-1) : items[0]);

// What the card says beyond the numbers, each checked here.
const refuse = (why: string) => {
  throw new Error("The card's wording no longer fits " + relative(root, input) + ": " + why);
};
if (!ahead.length || !behind.length) refuse("this engine is first or last, and the headline names engines on both sides of it.");
if (names(ahead).some((name) => names(behind).includes(name))) refuse("an engine is both ahead of this one and behind it.");
if (ahead.some((row) => !row.config.where.startsWith("native"))) refuse("an engine ahead of this one does not run natively.");
for (const row of rows) {
  if (runsOf(row.config.name, short.name).some((r) => r.same < short.newTokens) || runsOf(row.config.name, long.name).some((r) => r.same < long.newTokens)) refuse(row.config.name + " did not reproduce PyTorch's tokens in every run.");
}
// "With smaller weights they lead by more": every smaller-weights configuration of an engine ahead, against this engine at the same size.
const mineAt = (size: number) => measured.find((row) => row.config.engine === "ours" && bits(row.config.precision) === size)!.rate;
for (const row of ahead) {
  const smaller = measured.filter((other) => other.config.label === row.config.label && other.config.where === row.config.where && bits(other.config.precision) < 32);
  if (smaller.some((other) => other.rate / mineAt(bits(other.config.precision)) <= row.rate / mine.rate)) refuse(row.config.label + " (" + row.config.where + ") does not lead by more with smaller weights.");
}

const n = (value: number) => (value >= 100 ? value.toFixed(0) : value >= 10 ? value.toFixed(1) : value.toFixed(2));
const repository = JSON.parse(readFileSync(join(root, "package.json"), "utf8")).repository.url.replace(/^git\+https:\/\//, "").replace(/\.git$/, "");
const runsEach = results.rounds * results.runsPerRound;
const headline = ["Ahead of " + listed(names(behind)) + ".", "Behind " + listed(names(ahead)) + ", which run natively."];
const under = "Tokens per second with 32-bit weights: same Mac, same model, same tokens out.";
const foot = [
  "A separate benchmark from the tour: headless, " + short.promptTokens + "-token prompt, median of " + runsEach + " runs.",
  "With smaller weights, " + listed(names(ahead)) + " lead by more.",
  "Method and every run: " + repository,
];

// The page is laid out for 1280 x 720, like the demo page, and drawn at 1.5 device pixels per pixel.
// Nothing on it moves by itself: draw(t) sets every style for the moment t, so each frame is the same on every run.
const TRACK = 588;
const html = String.raw`<!doctype html><meta charset="utf-8"><style>
html, body { margin: 0; width: 1280px; height: 720px; overflow: hidden; background: #f5f2ea; color: #1d1c1a; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, "Segoe UI", sans-serif; -webkit-font-smoothing: antialiased; }
main { position: absolute; left: 48px; right: 48px; top: 28px; }
h1 { margin: 0; font: 400 39px/1.16 ui-serif, "New York", "Iowan Old Style", Charter, Georgia, serif; letter-spacing: -0.012em; }
h1 span { display: block; }
.under { margin: 12px 0 14px; font-size: 26px; color: #57534b; }
.row { display: flex; align-items: center; height: 46px; margin: 0 -12px; padding: 0 12px; border-radius: 10px; }
.name { width: 506px; flex: none; font-size: 30px; font-weight: 600; letter-spacing: -0.012em; white-space: nowrap; }
.name small { margin-left: 10px; font-size: 23px; font-weight: 400; letter-spacing: 0; color: #8a857b; }
.track { position: relative; flex: 1; height: 28px; }
.bar { position: absolute; left: 0; top: 0; height: 28px; border-radius: 4px; background: #3f3c37; }
.rate { position: absolute; top: -6px; font-size: 32px; line-height: 40px; font-weight: 700; font-variant-numeric: tabular-nums; }
.mine { background: #faece4; }
.mine .name, .mine .rate { color: #9e3f1c; }
.mine .name small { color: #9e3f1c; opacity: 0.75; }
.mine .bar { background: #c2552d; }
.foot { margin-top: 14px; font-size: 29px; line-height: 39px; color: #57534b; }
.foot div:first-child { color: #1d1c1a; }
</style><main></main><script>
const card = __CARD__;
const main = document.querySelector("main");
const add = (parent, tag, cls, text, at) => {
  const el = parent.appendChild(document.createElement(tag));
  el.className = cls;
  el.textContent = text;
  if (at !== undefined) el.dataset.at = at;
  return el;
};
const h1 = add(main, "h1", "", "");
card.headline.forEach((line, i) => add(h1, "span", "", line, 0.7 + i * 0.45));
add(main, "div", "under", card.under, 1.7);
card.rows.forEach((row, i) => {
  const el = add(main, "div", "row" + (row.mine ? " mine" : ""), "", 2.2 + i * 0.14);
  add(add(el, "div", "name", row.label), "small", "", row.where);
  const track = add(el, "div", "track", "");
  const bar = add(track, "div", "bar", "");
  bar.dataset.grow = 2.3 + i * 0.14;
  bar.dataset.width = row.width;
  add(track, "div", "rate", row.shown);
});
const foot = add(main, "div", "foot", "");
card.foot.forEach((line, i) => add(foot, "div", "", line, 4.8 + i * 0.4));
const ease = (x) => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
window.draw = (t) => {
  for (const el of document.querySelectorAll("[data-at]")) {
    const shown = ease((t - el.dataset.at) / 0.7);
    el.style.opacity = shown;
    el.style.transform = "translateY(" + (1 - shown) * 12 + "px)";
  }
  for (const bar of document.querySelectorAll(".bar")) {
    const grown = ease((t - bar.dataset.grow) / 1.2);
    bar.style.width = bar.dataset.width * grown + "px";
    bar.nextElementSibling.style.left = bar.dataset.width * grown + 12 + "px";
    bar.nextElementSibling.style.opacity = grown;
  }
};
draw(0);
</script>`.replace("__CARD__", () =>
  JSON.stringify({ headline, under, foot, rows: rows.map((row) => ({ label: row.config.label, where: row.config.where, shown: n(row.rate), width: Math.round((row.rate / rows[0].rate) * TRACK), mine: row === mine })) }),
);

// Where the comparison starts in the take: the end card is held for a while first.
const runFile = join(dirname(video), basename(video, extname(video)) + "-run.json");
if (!existsSync(video) || !existsSync(runFile)) throw new Error("No take at " + video + " with its run file beside it. pnpm record makes both.");
const take = JSON.parse(readFileSync(runFile, "utf8"));
const endCard = (take.beats as { beat: string; at: number }[]).find((b) => b.beat === "end");
if (!endCard) throw new Error(runFile + " has no end card.");
const probe = (args: string[]) => execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", ...args, video], { encoding: "utf8" }).trim();
const start = Math.round(Math.min(endCard.at + hold, Number(probe(["-show_entries", "format=duration", "-of", "csv=p=0"])) - FADE) * FPS) / FPS;
// The last keyframe at or before that moment. Packets are listed in decoding order, so the ones before it are whole frames of the take and nothing else.
const packets = probe(["-show_entries", "packet=pts_time,flags", "-of", "csv=p=0"]).split(/\s+/).map((line) => ({ at: Math.round(parseFloat(line) * FPS) / FPS, key: line.includes("K") }));
const copiedFrames = packets.findLastIndex((packet) => packet.key && packet.at <= start);
const keyframe = packets[copiedFrames].at;

const frameDir = mkdtempSync(join(tmpdir(), "gpt2-webgpu-card-"));
const ffmpeg = (args: string[]) => execFileSync("ffmpeg", ["-y", "-loglevel", "error", ...args], { stdio: "inherit" });
try {
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: WIDTH / 1280 })).newPage();
  await page.setContent(html);
  const moving = Math.round(SETTLED * FPS);
  for (let frame = 0; frame <= moving; frame++) {
    await page.evaluate((t) => (window as unknown as { draw: (t: number) => void }).draw(t), frame / FPS);
    await page.screenshot({ path: join(frameDir, String(frame).padStart(5, "0") + ".png") });
  }
  await page.screenshot({ path: out.replace(/\.mp4$/, ".png") });
  const shown = (await page.evaluate(() => document.body.innerText)).split("\n").map((line) => line.trim()).filter(Boolean);
  await browser.close();

  const copied = join(frameDir, "take.mp4");
  const added = join(frameDir, "card.mp4");
  ffmpeg(["-i", video, "-map", "0:v:0", "-c", "copy", "-frames:v", String(copiedFrames), copied]);
  const graph = [
    "[0:v]trim=end=" + (start - keyframe + FADE).toFixed(4) + ",setpts=PTS-STARTPTS,fps=" + FPS + "[end]",
    "[1:v]scale=" + WIDTH + ":" + HEIGHT + ":flags=lanczos:in_range=pc:out_range=tv,format=yuv420p,tpad=stop_mode=clone:stop_duration=" + LENGTH + ",fps=" + FPS + "[card]",
    "[end][card]xfade=transition=fade:duration=" + FADE + ":offset=" + (start - keyframe).toFixed(4) + ",format=yuv420p[v]",
  ];
  ffmpeg(["-ss", (keyframe - 0.5 / FPS).toFixed(4), "-i", video, "-framerate", String(FPS), "-i", join(frameDir, "%05d.png"), "-filter_complex", graph.join(";"), "-map", "[v]", "-c:v", "libx264", "-crf", "18", "-t", (start - keyframe + LENGTH).toFixed(4), added]);
  // Copied frames can only be joined to ones encoded with the same parameters.
  const parameters = (file: string) => execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=extradata_hash,width,height,r_frame_rate,pix_fmt,time_base", "-show_data_hash", "sha256", "-of", "default=nw=1", file], { encoding: "utf8" });
  if (parameters(copied) !== parameters(added)) throw new Error("This ffmpeg does not encode the card the way the take was encoded, so the two cannot be joined without re-encoding the take:\n" + parameters(copied) + parameters(added));
  writeFileSync(join(frameDir, "list.txt"), "file '" + copied + "'\nfile '" + added + "'\n");
  ffmpeg(["-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"), "-c", "copy", "-movflags", "+faststart", out]);

  const comparison = { at: start, seconds: LENGTH, from: relative(root, input), measured: results.started, rows: rows.map((row) => ({ config: row.config.name, label: row.config.label, where: row.config.where, tokensPerSecond: row.rate, shown: n(row.rate) })), shown };
  writeFileSync(out.replace(/\.mp4$/, "-run.json"), JSON.stringify({ ...take, comparison }, null, 1));
  for (const row of rows) console.log(n(row.rate).padStart(6) + "  " + row.config.label + " (" + row.config.where + ")");
  console.log("The comparison starts at " + start.toFixed(2) + " s and lasts " + LENGTH + " s; the take is copied up to " + keyframe.toFixed(2) + " s.");
  console.log("Wrote " + out + ", a still of the card, and the run file beside it.");
} finally {
  rmSync(frameDir, { recursive: true, force: true });
}
