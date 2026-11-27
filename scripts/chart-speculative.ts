// Draws docs/stage5/speculative.svg (and a PNG of it) from the runs saved in docs/stage5: what
// a cached pass costs by its number of rows, and what speculative decoding does to decode
// speed on each workload.
//   pnpm chart
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import { root } from "./chrome.ts";

interface PassRow { precision: string; cacheLength: number; rows: number; cells: { name: string; ms: number }[]; breakEvenAcceptance: number }
interface SpeculateRow { precision: string; workload: string; offTokensPerSec: number; onTokensPerSec: number; speedup: number; acceptanceRate: number; drafted: number; tokensPerPass: number }
interface Saved<T> { when: string; power: string; gpu: { userAgent: string; adapter: { vendor: string; architecture: string } }; summary: { rows: T[] } }
const dir = join(root, "docs", "stage5");
const load = <T>(name: string) => JSON.parse(readFileSync(join(dir, name + "-headless.json"), "utf8")) as Saved<T>;
const passes = load<PassRow>("passes");
const short = load<SpeculateRow>("speculate");
const long = load<SpeculateRow>("speculate-long");
const longHot = load<SpeculateRow>("speculate-long-t1");

const W = 1320;
const H = 930;
const text = (x: number, y: number, body: string, attrs = "") => '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" ' + attrs + ">" + body + "</text>";
const line = (x1: number, y1: number, x2: number, y2: number, attrs: string) => '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" ' + attrs + "/>";
const GREY = 'fill="#57606a"';
const COLORS: Record<string, string> = { fp32: "#d1242f", fp16: "#0969da", "int8-mixed": "#8250df" };
let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + "\" font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" font-size=\"13\" fill=\"#1f2328\">\n";
svg += '<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>\n';
svg += text(40, 38, "GPT-2 small on WebGPU: speculative decoding with an n-gram drafter", 'font-size="20" font-weight="600"');
svg += text(40, 62, "KV cache on, blocked matmul for prefill, split matmul for decode, fast layernorm and attention kernels. The output is the same tokens with drafting off and on; only the number of passes changes.", GREY);

// Left: the cost of a pass by its rows.
const left = { x: 70, y: 150, w: 520, h: 310 };
const cached = 128;
const maxRows = 17;
const maxMs = 20;
const px = (rows: number) => left.x + ((rows - 1) / (maxRows - 1)) * left.w;
const py = (ms: number) => left.y + left.h - (ms / maxMs) * left.h;
svg += text(left.x - 30, left.y - 46, "One cached pass over 1 to 17 rows, wall-clock ms (" + cached + " positions already cached)", 'font-size="15" font-weight="600"');
svg += text(left.x - 30, left.y - 28, "Solid: the pass speculative decoding runs, every row through the one-row kernels.", GREY + ' font-size="11.5"');
svg += text(left.x - 30, left.y - 13, "Dashed: the blocked many-row kernel, which does not round as a one-token pass does. Dotted: the rows as one-token passes.", GREY + ' font-size="11.5"');
for (let ms = 0; ms <= maxMs; ms += 5) {
  svg += line(left.x, py(ms), left.x + left.w, py(ms), 'stroke="#d0d7de" stroke-width="1"');
  svg += text(left.x - 8, py(ms) + 4, String(ms), GREY + ' text-anchor="end"');
}
for (const rows of [1, 2, 3, 5, 9, 17]) svg += text(px(rows), left.y + left.h + 18, String(rows), GREY + ' text-anchor="middle"');
svg += text(left.x + left.w / 2, left.y + left.h + 38, "rows in the pass (1 + draft tokens)", GREY + ' text-anchor="middle"');
const series = (precision: string, name: string) => passes.summary.rows.filter((row) => row.precision === precision && row.cacheLength === cached).map((row) => ({ rows: row.rows, ms: row.cells.find((cell) => cell.name === name)!.ms, p: row.breakEvenAcceptance }));
for (const precision of ["fp32", "fp16"]) {
  const verify = series(precision, "verify");
  const blocked = series(precision, "many-blocked");
  const path = (points: { rows: number; ms: number }[]) => points.map((point, i) => (i ? "L" : "M") + px(point.rows).toFixed(1) + " " + py(point.ms).toFixed(1)).join(" ");
  svg += '<path d="' + path(verify) + '" fill="none" stroke="' + COLORS[precision] + '" stroke-width="2.5"/>';
  svg += '<path d="' + path(blocked.filter((point) => point.rows > 1)) + '" fill="none" stroke="' + COLORS[precision] + '" stroke-width="1.8" stroke-dasharray="6 4"/>';
  // What the rows would cost as separate one-token passes.
  svg += line(px(1), py(verify[0].ms), px(maxRows * (maxMs / (verify[0].ms * maxRows)) > maxRows ? maxRows : maxMs / verify[0].ms), py(Math.min(maxMs, verify[0].ms * maxRows)), 'stroke="' + COLORS[precision] + '" stroke-width="1" stroke-dasharray="2 3" opacity="0.7"');
  for (const point of verify) {
    svg += '<circle cx="' + px(point.rows).toFixed(1) + '" cy="' + py(point.ms).toFixed(1) + '" r="3.5" fill="' + COLORS[precision] + '"/>';
    const above = precision === "fp32";
    if (point.rows === 1 || point.rows >= 5) svg += text(px(point.rows) + (above ? -6 : 8), py(point.ms) + (above ? -9 : 15), point.ms.toFixed(1), 'font-size="11" fill="' + COLORS[precision] + '" text-anchor="' + (above ? "end" : "start") + '"');
  }
  const row = precision === "fp32" ? 0 : 1;
  svg += line(left.x + 330, left.y + left.h - 46 + row * 18, left.x + 356, left.y + left.h - 46 + row * 18, 'stroke="' + COLORS[precision] + '" stroke-width="2.5"');
  svg += text(left.x + 362, left.y + left.h - 42 + row * 18, precision + ": " + verify[0].ms.toFixed(1) + " ms for one row", 'font-size="12" fill="' + COLORS[precision] + '"');
  svg += text(px(17) + 6, py(blocked[blocked.length - 1].ms) + 4, precision + " blocked", 'font-size="11" fill="' + COLORS[precision] + '"');
  svg += text(left.x - 30, left.y + left.h + 62 + row * 16, "Break-even at " + precision + ": " + verify.filter((point) => point.rows > 1).map((point) => (point.p * 100).toFixed(0) + "% of drafts right with " + (point.rows - 1)).join(", ") + ".", GREY + ' font-size="11.5"');
}
svg += text(left.x - 30, left.y + left.h + 96, "Extra rows are not nearly free: the split kernel reads each matrix again for every row, so each further row costs 0.6 to 1.0 ms against 3.3 ms for the first at fp32.", GREY + ' font-size="11.5"');

// Right: speedup by workload.
const right = { x: 700, y: 150, w: 580, h: 310 };
const maxSpeed = 3.5;
const sy = (speedup: number) => right.y + right.h - (speedup / maxSpeed) * right.h;
svg += text(right.x - 30, right.y - 46, "Decode speed with drafting on, as a multiple of drafting off (256 new tokens)", 'font-size="15" font-weight="600"');
svg += text(right.x - 30, right.y - 28, "Above each bar: tokens/sec with drafting on. Under each group: draft tokens accepted, at fp32.", GREY + ' font-size="11.5"');
for (let s = 0; s <= maxSpeed; s += 0.5) {
  svg += line(right.x, sy(s), right.x + right.w, sy(s), 'stroke="' + (s === 1 ? "#1f2328" : "#d0d7de") + '" stroke-width="' + (s === 1 ? 1.5 : 1) + '"');
  svg += text(right.x - 8, sy(s) + 4, s.toFixed(1) + "x", GREY + ' text-anchor="end"');
}
const bars = (rows: SpeculateRow[], box: { x: number; w: number }, base: number, label: (row: SpeculateRow) => string, precisions: string[]) => {
  const workloads = [...new Set(rows.map((row) => row.workload))];
  const group = box.w / workloads.length;
  const width = Math.min(34, (group - 24) / precisions.length);
  workloads.forEach((workload, w) => {
    precisions.forEach((precision, i) => {
      const row = rows.find((r) => r.workload === workload && r.precision === precision);
      if (!row) return;
      const x = box.x + w * group + (group - width * precisions.length) / 2 + i * width;
      const top = base - (row.speedup / maxSpeed) * right.h;
      svg += '<rect x="' + x.toFixed(1) + '" y="' + top.toFixed(1) + '" width="' + (width - 3).toFixed(1) + '" height="' + (base - top).toFixed(1) + '" fill="' + COLORS[precision] + '"/>';
      svg += text(x + (width - 3) / 2, top - 16, row.speedup.toFixed(2) + "x", 'font-size="10.5" font-weight="600" text-anchor="middle"');
      svg += text(x + (width - 3) / 2, top - 4, row.onTokensPerSec.toFixed(0), GREY + ' font-size="10" text-anchor="middle"');
    });
    const first = rows.find((r) => r.workload === workload && r.precision === precisions[0])!;
    svg += text(box.x + w * group + group / 2, base + 18, label(first), 'font-weight="600" text-anchor="middle"');
    svg += text(box.x + w * group + group / 2, base + 34, first.drafted ? (first.acceptanceRate * 100).toFixed(0) + "% of " + first.drafted + " accepted" : "no drafts", GREY + ' font-size="11" text-anchor="middle"');
    svg += text(box.x + w * group + group / 2, base + 49, first.tokensPerPass.toFixed(2) + " tokens per pass", GREY + ' font-size="11" text-anchor="middle"');
  });
};
bars(short.summary.rows, right, right.y + right.h, (row) => row.workload, ["fp32", "fp16", "int8-mixed"]);
["fp32", "fp16", "int8-mixed"].forEach((precision, i) => {
  svg += '<rect x="' + (right.x + 16 + i * 96) + '" y="' + (right.y + 8) + '" width="12" height="12" fill="' + COLORS[precision] + '"/>';
  svg += text(right.x + 33 + i * 96, right.y + 19, precision, 'font-size="12"');
});

// Bottom: runs of 3,000 tokens, where the context slides.
const bottom = { x: 70, y: 660, w: 1210, h: 130 };
svg += text(40, bottom.y - 62, "Runs of 3,000 new tokens, past the end of the 1,024-token context (it slides to its most recent 256 tokens): fp32 and int8-mixed", 'font-size="15" font-weight="600"');
svg += text(40, bottom.y - 44, "Left five: the same workloads, longer. Sampled at temperature 0.8, GPT-2 small starts repeating itself within a few thousand tokens, and the drafter starts to hit on prose too.", GREY + ' font-size="11.5"');
svg += text(40, bottom.y - 28, "Right two: the two sampled workloads at temperature 1.0, where the text does not fall into repetition. Ordinary prose stays at 1.0x.", GREY + ' font-size="11.5"');
const scale = bottom.h / right.h;
const by = (speedup: number) => bottom.y + bottom.h - (speedup / maxSpeed) * right.h * scale;
for (const s of [0, 1, 2, 3]) {
  svg += line(bottom.x, by(s), bottom.x + bottom.w, by(s), 'stroke="' + (s === 1 ? "#1f2328" : "#d0d7de") + '" stroke-width="' + (s === 1 ? 1.5 : 1) + '"');
  svg += text(bottom.x - 8, by(s) + 4, s.toFixed(1) + "x", GREY + ' text-anchor="end"');
}
const longRows = [...long.summary.rows, ...longHot.summary.rows.map((row) => ({ ...row, workload: row.workload + ", T = 1.0" }))];
{
  const workloads = [...new Set(longRows.map((row) => row.workload))];
  const group = bottom.w / workloads.length;
  workloads.forEach((workload, w) => {
    ["fp32", "int8-mixed"].forEach((precision, i) => {
      const row = longRows.find((r) => r.workload === workload && r.precision === precision)!;
      const x = bottom.x + w * group + group / 2 - 40 + i * 40;
      svg += '<rect x="' + x.toFixed(1) + '" y="' + by(row.speedup).toFixed(1) + '" width="36" height="' + (by(0) - by(row.speedup)).toFixed(1) + '" fill="' + COLORS[precision] + '"/>';
      svg += text(x + 18, by(row.speedup) - 4, row.speedup.toFixed(2) + "x", 'font-size="10.5" font-weight="600" text-anchor="middle"');
    });
    const first = longRows.find((r) => r.workload === workload && r.precision === "fp32")!;
    svg += text(bottom.x + w * group + group / 2, by(0) + 18, workload, 'font-weight="600" text-anchor="middle"');
    svg += text(bottom.x + w * group + group / 2, by(0) + 34, (first.acceptanceRate * 100).toFixed(0) + "% of " + first.drafted + ", " + first.tokensPerPass.toFixed(2) + " per pass", GREY + ' font-size="11" text-anchor="middle"');
  });
}

const chrome = /Chrome\/(\d+)/.exec(passes.gpu.userAgent)?.[1] ?? "?";
const all = [passes, short, long, longHot];
const times = all.map((d) => d.when).sort();
const footer = [
  "MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB. " + [...new Set(all.map((d) => d.power))].join("; ") + ". Headless Chrome " + chrome + ", WebGPU adapter " + passes.gpu.adapter.vendor + " / " + passes.gpu.adapter.architecture + ". Measured " + times[0].slice(0, 10) + " " + times[0].slice(11, 16) + " to " + times[times.length - 1].slice(11, 16) + " UTC.",
  "Pass cost: median of 15 passes after 3 untimed, from starting the pass to holding an argmax of every row whose logits were read back. Speed: decode tokens over the wall-clock time of the decode passes, each timed until its tokens were sampled;",
  "median of 3 runs with drafting off and 3 with it on, alternating (1 each for the 3,000-token runs). Drafter: longest match of at least 3 tokens among the 8 most recent occurrences; draft length 1, doubling to 16 while every draft is accepted.",
];
footer.forEach((body, i) => (svg += text(40, H - 58 + i * 18, body, GREY + ' font-size="11.5"')));
svg += "\n</svg>\n";
writeFileSync(join(dir, "speculative.svg"), svg);

const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent('<body style="margin:0">' + svg + "</body>");
await page.screenshot({ path: join(dir, "speculative.png") });
await browser.close();
console.log("Wrote " + join(dir, "speculative.svg") + " and speculative.png");
