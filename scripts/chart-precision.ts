// Draws docs/stage4/precision.svg (and a PNG of it) from the runs saved in docs/stage4: where a
// cached decode step's time goes with the weights stored as fp32, fp16, and int8, decode
// speed across the context, and memory, speed, and quality side by side.
//   pnpm chart
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import type { BreakdownBench, GenerateBench, PrefillBench, QualityBench } from "../src/pages/bench.ts";
import { root } from "./chrome.ts";

type Saved<T> = T & { when: string; power: string; powerAfter: string };
const dir = join(root, "docs", "stage4");
const load = <T>(name: string) => JSON.parse(readFileSync(join(dir, name + "-headless.json"), "utf8")) as Saved<T>;
const suffix = (precision: string) => (precision === "fp32" ? "" : "-" + precision);
const PRECISIONS = [
  { name: "fp32", color: "#d1242f" },
  { name: "fp16", color: "#0969da" },
  { name: "int8", color: "#1a7f37" },
  { name: "int8-mixed", color: "#8250df" },
].map((p) => ({ ...p, decode: load<GenerateBench>("kv-cache-blocked-split-fast" + suffix(p.name) + "-1000"), breakdown: load<BreakdownBench>("breakdown-split-fast" + suffix(p.name)) }));
const prefill = load<PrefillBench>("prefill");
const quality = load<QualityBench>("quality");
// The most that halving and quartering the bytes could give at a short context, in tokens/sec
// (docs/stage3b.md): the fp32 step with its matmul time divided by 2 and by 4.
const CEILING: Record<string, number> = { fp16: 408, int8: 529 };

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const W = 1320;
const H = 960;
const text = (x: number, y: number, body: string, attrs = "") => '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" ' + attrs + ">" + body + "</text>";
const line = (x1: number, y1: number, x2: number, y2: number, attrs: string) => '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" ' + attrs + "/>";
const GREY = 'fill="#57606a"';
let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + "\" font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" font-size=\"13\" fill=\"#1f2328\">\n";
svg += '<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>\n';
svg += text(40, 38, "GPT-2 small on WebGPU: the weights stored as fp32, fp16, and int8", 'font-size="20" font-weight="600"');
svg += text(40, 62, "KV cache on, blocked matmul for prefill, split matmul for decode, fast layernorm and attention kernels. Only how the matmul weights are stored changes; all arithmetic stays fp32.", GREY);

// Top: where one cached decode step goes.
const isMatmul = (kernel: string) => kernel === "logits" || kernel.endsWith(".attn.c_attn") || kernel.endsWith(".attn") || kernel.endsWith(".mlp.c_fc") || kernel.endsWith(".mlp");
// Wall-clock milliseconds for each token of the generation runs, the median across runs.
const perToken = Object.fromEntries(PRECISIONS.map((p) => [p.name, Array.from({ length: p.decode.runs[0].length }, (_, i) => median(p.decode.runs.map((ms) => ms[i])))]));
// The bytes the matmuls read: the quantized copies, or at fp32 twice what the fp16 copies hold.
const fp16Copies = PRECISIONS[1].breakdown.weights.quantizedCopies;
const steps = [16, 980].flatMap((cacheLength) =>
  PRECISIONS.map((p) => {
    const point = p.breakdown.points.find((q) => q.cacheLength === cacheLength)!;
    const matmulMs = median(point.profiles.map((profile) => sum(profile.filter((k) => isMatmul(k.name)).map((k) => k.ns)) / 1e6));
    const otherMs = median(point.profiles.map((profile) => sum(profile.filter((k) => !isMatmul(k.name)).map((k) => k.ns)) / 1e6));
    // The whole step is what generation pays per token around this length: a mean of 32
    // tokens, because one token is timed to 0.1 ms.
    const at = cacheLength - p.decode.promptTokens;
    const window = perToken[p.name].slice(Math.max(1, at - 8), at + 24);
    const stepMs = sum(window) / window.length;
    const matmulBytes = p.name === "fp32" ? 2 * fp16Copies : p.breakdown.weights.quantizedCopies;
    return { precision: p.name, cacheLength, parts: [matmulMs, otherMs, stepMs - matmulMs - otherMs], stepMs, matmulBytes, gbPerSec: matmulBytes / matmulMs / 1e6 };
  }),
);
const colors = ["#0969da", "#8250df", "#d0d7de"];
const names = ["matmuls: reading the weights", "layernorm, attention, and the other kernels", "between and around the kernels"];
const barX = 300;
const barWidth = 640;
const barMax = Math.ceil(Math.max(...steps.map((s) => s.stepMs)));
svg += text(40, 100, "One cached decode step, milliseconds", 'font-weight="600"');
names.forEach((name, i) => {
  const x = [300, 520, 830][i];
  svg += '<rect x="' + x + '" y="89" width="14" height="14" fill="' + colors[i] + '"/>' + text(x + 20, 101, name, 'font-size="12"');
});
steps.forEach((step, i) => {
  const top = 118 + i * 31 + (i > 3 ? 12 : 0);
  svg += text(40, top + 16, step.precision + ", " + step.cacheLength + " positions cached", 'font-size="12"');
  let x = barX;
  step.parts.forEach((ms, j) => {
    const width = (ms / barMax) * barWidth;
    svg += '<rect x="' + x.toFixed(1) + '" y="' + top + '" width="' + Math.max(0, width).toFixed(1) + '" height="22" fill="' + colors[j] + '"/>';
    if (width > 34) svg += text(x + width / 2, top + 16, ms.toFixed(2), 'text-anchor="middle" font-size="12" font-weight="600" fill="' + (j === 2 ? "#1f2328" : "#ffffff") + '"');
    x += width;
  });
  svg += text(x + 8, top + 16, step.stepMs.toFixed(2) + " ms; the matmuls read " + (step.matmulBytes / 1e6).toFixed(0) + " MB at " + step.gbPerSec.toFixed(0) + " GB/s", 'font-weight="600" font-size="12"');
});
svg += "\n";

// Bottom left: decode tokens per second against sequence length.
const panel = { x: 90, top: 440, height: 340, width: 440 };
svg += '<rect x="' + panel.x + '" y="' + panel.top + '" width="' + panel.width + '" height="' + panel.height + '" fill="none" stroke="#d0d7de"/>\n';
const decodeLines = PRECISIONS.map((p) => {
  const ms = perToken[p.name];
  const points: { x: number; y: number }[] = [];
  // A 33-token running mean: single tokens are timed to 0.1 ms, which is coarse against a 2.5 ms step.
  for (let i = 17; i < ms.length - 16; i++) points.push({ x: p.decode.promptTokens + i, y: 1000 / (sum(ms.slice(i - 16, i + 17)) / 33) });
  return { ...p, points };
});
const sx = (x: number) => panel.x + (x / 1024) * panel.width;
const rateMax = Math.ceil(Math.max(...decodeLines.flatMap((l) => l.points.map((p) => p.y))) / 100) * 100;
const sy = (rate: number) => panel.top + panel.height * (1 - rate / rateMax);
svg += text(panel.x, panel.top - 28, "Decode: tokens per second", 'font-weight="600"') + text(panel.x, panel.top - 10, "greedy from an 8-token prompt to 1,000 new tokens", GREY + ' font-size="12"');
for (let x = 0; x <= 1000; x += 200) svg += line(sx(x), panel.top, sx(x), panel.top + panel.height, 'stroke="#eaeef2"') + text(sx(x), panel.top + panel.height + 18, String(x), 'text-anchor="middle" ' + GREY);
svg += text(panel.x + panel.width / 2, panel.top + panel.height + 40, "sequence length (tokens)", 'text-anchor="middle" ' + GREY);
for (let rate = 0; rate <= rateMax; rate += 100) svg += line(panel.x, sy(rate), panel.x + panel.width, sy(rate), 'stroke="#eaeef2"') + text(panel.x - 8, sy(rate) + 4, String(rate), 'text-anchor="end" ' + GREY);
for (const l of decodeLines) svg += '<path d="' + l.points.map((p, i) => (i ? "L" : "M") + sx(p.x).toFixed(1) + "," + sy(p.y).toFixed(1)).join("") + '" fill="none" stroke="' + l.color + '" stroke-width="2"/>\n';
decodeLines.forEach((l, i) => {
  const y = panel.top + panel.height - 76 + i * 18;
  svg += line(panel.x + 14, y - 4, panel.x + 38, y - 4, 'stroke="' + l.color + '" stroke-width="3"') + text(panel.x + 46, y, l.name + ": " + l.points[0].y.toFixed(0) + "/s at the start, " + l.points[l.points.length - 1].y.toFixed(0) + "/s at the end", 'font-size="12"');
});

// Bottom right: memory, speed, and quality side by side.
const rate = (r: GenerateBench, n: number) => median(r.runs.map((ms) => (n - 1) / (sum(ms.slice(1, n)) / 1000)));
const prefillMs = (precision: string, length: number) => median(prefill.configs.find((c) => c.options.precision === precision)!.ms[prefill.lengths.indexOf(length)]);
const base = PRECISIONS[0];
const rows = quality.precisions.map((q) => {
  const timed = PRECISIONS.find((p) => p.name === q.precision);
  const short = timed && rate(timed.decode, 16);
  return [
    q.precision,
    (q.weights.model / 1e6).toFixed(0) + " MB",
    (q.weights.perDecodeToken / 1e6).toFixed(0) + " MB",
    short ? short.toFixed(0) + (timed === base ? "" : " (" + (short / rate(base.decode, 16)).toFixed(2) + "x)") : "as int8",
    CEILING[q.precision] ? CEILING[q.precision] + " (" + (CEILING[q.precision] / 279.9).toFixed(2) + "x)" : "",
    timed ? rate(timed.decode, 1000).toFixed(0) + (timed === base ? "" : " (" + (rate(timed.decode, 1000) / rate(base.decode, 1000)).toFixed(2) + "x)") : "as int8",
    timed ? prefillMs(q.precision, 1000).toFixed(0) + " ms" : "as int8",
    q.perplexity.toFixed(2),
    ((q.top1.engineFp32 / quality.positions) * 100).toFixed(1) + "%",
    median(q.greedy.map((g) => g.matched)) + " of " + quality.greedyTokens,
  ];
});
const table = { x: 600, top: 440 };
const columns = [
  { title: ["weights", "stored as"], x: 0 },
  { title: ["model", "on the GPU"], x: 96 },
  { title: ["read per", "decode token"], x: 176 },
  { title: ["decode tokens/sec", "over 16 tokens"], x: 262 },
  { title: ["stage 3b said", "at most"], x: 372 },
  { title: ["decode tokens/sec", "over 1,000"], x: 462 },
  { title: ["prefill,", "1,000 tokens"], x: 572 },
];
const columns2 = [
  { title: ["weights", "stored as"], x: 0 },
  { title: ["perplexity", ""], x: 96 },
  { title: ["next token same", "as fp32's"], x: 176 },
  { title: ["greedy tokens equal to fp32's before", "the first that differs (median of 5 prompts)"], x: 300 },
];
svg += text(table.x, table.top - 28, "Memory, speed, and quality side by side", 'font-weight="600"') + text(table.x, table.top - 10, "int8-mixed: block matrices int8, token table fp16. int8-tensor: one scale per matrix instead of one per row.", GREY + ' font-size="12"');
const drawTable = (top: number, cols: typeof columns, cells: (row: string[]) => string[], body: string[][]) => {
  cols.forEach((c) => c.title.forEach((t, i) => (svg += text(table.x + c.x, top + 16 + i * 15, t, GREY + ' font-size="12"'))));
  svg += line(table.x, top + 40, table.x + 690, top + 40, 'stroke="#d0d7de"');
  body.forEach((row, r) => {
    const color = PRECISIONS.find((p) => p.name === row[0])?.color ?? "#57606a";
    cells(row).forEach((cell, c) => (svg += text(table.x + cols[c].x, top + 62 + r * 22, cell, c === 0 ? 'font-weight="600" fill="' + color + '"' : "")));
  });
};
drawTable(table.top, columns, (row) => row.slice(0, 7), rows.filter((row) => row[0] !== "int8-tensor"));
drawTable(table.top + 150, columns2, (row) => [row[0], row[7], row[8], row[9]], rows);
svg += text(table.x, table.top + 330, "Perplexity and next-token agreement over " + quality.positions + " positions of " + quality.passages.length + " passages (" + quality.passages.map((p) => p.name).join(", ") + ").", GREY + ' font-size="12"');
svg += "\n";

const any = base.breakdown;
const chrome = /Chrome\/(\d+)/.exec(any.gpu.userAgent)?.[1] ?? "?";
const all = [...PRECISIONS.flatMap((p) => [p.decode, p.breakdown]), prefill, quality];
const powers = [...new Set(all.flatMap((d) => [d.power, d.powerAfter]))].join(" / ");
const times = all.map((d) => d.when).sort();
const footer = [
  "MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB. " + powers + ". Headless Chrome " + chrome + ", WebGPU adapter " + any.gpu.adapter.vendor + " / " + any.gpu.adapter.architecture + ". Measured " + times[0].slice(0, 10) + " " + times[0].slice(11, 16) + " to " + times[times.length - 1].slice(11, 16) + " UTC in one session.",
  "Top: GPU time of each kernel from timestamp queries, median of 8 profiled steps; the bar's length is the wall-clock time per token in the generation runs around that length (mean of 32 tokens).",
  "GB/s is the bytes of weights the matmuls read divided by the matmuls' GPU time. Decode: wall-clock per token after the logits readback, median of " + base.decode.runs.length + " runs; the chart is a 33-token running mean.",
  "Prefill: one pass over a 1,000-token prompt until the last logits are read back, median of " + prefill.reps + ". Each quantized precision is checked against PyTorch running the same quantized weights (pnpm compare).",
];
footer.forEach((body, i) => (svg += text(40, 868 + i * 20, body, GREY + ' font-size="12"')));
svg += "\n</svg>\n";
writeFileSync(join(dir, "precision.svg"), svg);

const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent('<body style="margin:0">' + svg + "</body>");
await page.screenshot({ path: join(dir, "precision.png") });
await browser.close();
console.log("Wrote " + join(dir, "precision.svg") + " and precision.png");
for (const step of steps) console.log((step.precision + ", " + step.cacheLength + " cached").padEnd(26) + " step " + step.stepMs.toFixed(3) + " ms: matmuls " + step.parts[0].toFixed(3) + ", other kernels " + step.parts[1].toFixed(3) + ", outside " + step.parts[2].toFixed(3) + "; matmul weights " + (step.matmulBytes / 1e6).toFixed(1) + " MB at " + step.gbPerSec.toFixed(1) + " GB/s");
for (const row of rows) console.log(row.join(" | "));
for (const p of PRECISIONS) console.log(p.name.padEnd(12) + " decode tokens/sec over 16, 256, 512, 1000 tokens: " + [16, 256, 512, 1000].map((n) => rate(p.decode, n).toFixed(1)).join(", ") + "; prefill ms at " + prefill.lengths.join(", ") + ": " + prefill.lengths.map((length) => prefillMs(p.name, length).toFixed(1)).join(", ") + "; " + p.decode.when + " " + p.decode.power + "; breakdown " + p.breakdown.when + " " + p.breakdown.power);
console.log("fp32 again: " + [16, 256, 512, 1000].map((n) => rate(load<GenerateBench>("kv-cache-blocked-split-fast-1000-again"), n).toFixed(1)).join(", ") + "; prefill " + prefill.when + " " + prefill.power + "; quality " + quality.when + " " + quality.power);
