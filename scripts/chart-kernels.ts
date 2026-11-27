// Draws docs/stage3/kernels.svg (and a PNG of it) from the runs saved in docs/stage3:
// each matmul kernel alone, for many rows and for one row, and what each does to prefill
// and to decode end to end.
//   pnpm chart
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import type { KernelBench, RooflineBench } from "../src/bench/kernel-lab.ts";
import type { GenerateBench, PrefillBench } from "../src/pages/bench.ts";
import { root } from "./chrome.ts";

type Saved<T> = T & { when: string; power: string; powerAfter: string };
const dir = join(root, "docs", "stage3");
const load = <T>(name: string, from = dir) => JSON.parse(readFileSync(join(from, name + "-headless.json"), "utf8")) as Saved<T>;
const kernels = load<KernelBench>("kernels");
const roofline = load<RooflineBench>("roofline");
const prefill = load<PrefillBench>("prefill-kernels");
const decode = [
  { name: "naive", data: load<GenerateBench>("kv-cache-1000", join(root, "docs", "stage2")) },
  { name: "split", data: load<GenerateBench>("kv-cache-blocked-split-1000") },
  { name: "split-transposed", data: load<GenerateBench>("kv-cache-blocked-split-transposed-1000") },
];

const COLORS: Record<string, string> = { naive: "#d1242f", tiled: "#9a6700", blocked: "#0969da", split: "#1a7f37", "split-transposed": "#8250df" };
const LABELS: Record<string, string> = { naive: "naive", tiled: "tiled (workgroup storage)", blocked: "blocked (4 x 4 per invocation)", split: "split (many invocations per output)", "split-transposed": "split, transposed weights" };
const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

// One transformer block's four matmuls, per kernel: total multiply-adds over total time for
// 1,024 rows, and total weight bytes over total time for one row with cold weights.
const blockShapes = kernels.cases.filter((c) => c.n !== 50257);
const kernelBars = ["naive", "tiled", "blocked", "split", "split-transposed"].map((name) => {
  const many = blockShapes.filter((c) => c.kernel === name && c.rows === 1024);
  const one = blockShapes.filter((c) => c.kernel === name && c.rows === 1);
  return {
    name,
    gmacPerSec: sum(many.map((c) => c.rows * c.k * c.n)) / (sum(many.map((c) => median(c.gpuMs))) / 1000) / 1e9,
    weightGBs: sum(one.map((c) => c.k * c.n * 4)) / (sum(one.map((c) => median(c.coldGpuMs))) / 1000) / 1e9,
  };
});
const peak = Math.max(...roofline.points.filter((p) => p.correct).map((p) => p.bytes / (median(p.gpuMs) / 1000) / 1e9));

const W = 1320;
const H = 910;
const text = (x: number, y: number, body: string, attrs = "") => '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" ' + attrs + ">" + body + "</text>";
const line = (x1: number, y1: number, x2: number, y2: number, attrs: string) => '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" ' + attrs + "/>";
const GREY = 'fill="#57606a"';
let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + "\" font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" font-size=\"13\" fill=\"#1f2328\">\n";
svg += '<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>\n';
svg += text(40, 38, "GPT-2 small on WebGPU: matmul kernels for prefill and for decode", 'font-size="20" font-weight="600"');
svg += text(40, 62, "Prefill multiplies a matrix by a matrix and is limited by arithmetic. Decode multiplies a matrix by one vector and is limited by reading the weights.", GREY);

// Top row: horizontal bars.
function bars(x: number, y: number, title: string, subtitle: string, values: { name: string; value: number }[], unit: string, max: number, marker?: { value: number; label: string }) {
  const width = 400;
  const labelWidth = 200;
  svg += text(x, y, title, 'font-weight="600"') + text(x, y + 18, subtitle, GREY + ' font-size="12"');
  values.forEach((v, i) => {
    const top = y + 34 + i * 30;
    svg += text(x, top + 15, LABELS[v.name], 'font-size="12"');
    svg += '<rect x="' + (x + labelWidth) + '" y="' + top + '" width="' + Math.max(1, (v.value / max) * width).toFixed(1) + '" height="20" fill="' + COLORS[v.name] + '"/>';
    // The value goes inside a long bar, so it cannot collide with the marker line.
    const inside = v.value / max > 0.5;
    svg += text(x + labelWidth + (v.value / max) * width + (inside ? -8 : 6), top + 15, v.value.toFixed(v.value < 100 ? 1 : 0) + " " + unit, 'font-weight="600" ' + (inside ? 'text-anchor="end" fill="#ffffff"' : 'fill="' + COLORS[v.name] + '"'));
  });
  if (marker) {
    const mx = x + labelWidth + (marker.value / max) * width;
    svg += line(mx, y + 28, mx, y + 34 + values.length * 30, 'stroke="#1f2328" stroke-dasharray="4 3"');
    svg += text(mx, y + 34 + values.length * 30 + 14, marker.label, 'text-anchor="middle" font-size="12"');
  }
  svg += "\n";
}
bars(40, 100, "Many rows: one block's four matmuls on 1,024 rows", "billions of multiply-adds per second, each kernel alone", kernelBars.map((k) => ({ name: k.name, value: k.gmacPerSec })), "G/s", Math.max(...kernelBars.map((k) => k.gmacPerSec)) * 1.12);
bars(700, 100, "One row: one block's four matmuls, weights not in cache", "GB of weights read per second, each kernel alone", kernelBars.map((k) => ({ name: k.name, value: k.weightGBs })), "GB/s", peak * 1.25, { value: peak, label: "measured peak read, " + peak.toFixed(0) + " GB/s" });

// Bottom row: end to end.
const panel = { top: 370, height: 380, width: 500 };
const left = { x: 90, ...panel };
const right = { x: 740, ...panel };
for (const p of [left, right]) svg += '<rect x="' + p.x + '" y="' + p.top + '" width="' + p.width + '" height="' + p.height + '" fill="none" stroke="#d0d7de"/>\n';

// Prefill: prompt tokens per second against prompt length, log x.
const prefillLines = prefill.configs.map((c) => ({ name: c.name.split("+")[1] ?? "naive", points: prefill.lengths.map((length, i) => ({ x: length, y: length / (median(c.ms[i]) / 1000), ms: median(c.ms[i]) })) }));
const xMinLog = Math.log2(Math.min(...prefill.lengths));
const xMaxLog = Math.log2(1024);
const sxP = (tokens: number) => left.x + ((Math.log2(tokens) - xMinLog) / (xMaxLog - xMinLog)) * left.width;
const rateMax = Math.ceil(Math.max(...prefillLines.flatMap((l) => l.points.map((p) => p.y))) / 2000) * 2000;
const syP = (rate: number) => left.top + left.height * (1 - rate / rateMax);
svg += text(left.x, left.top - 28, "Prefill: prompt tokens per second", 'font-weight="600"') + text(left.x, left.top - 10, "KV cache on; the label at each line's end is the time for the longest prompt", GREY + ' font-size="12"');
for (const length of prefill.lengths) svg += line(sxP(length), left.top, sxP(length), left.top + left.height, 'stroke="#eaeef2"') + text(sxP(length), left.top + left.height + 18, String(length), 'text-anchor="middle" ' + GREY);
svg += text(left.x + left.width / 2, left.top + left.height + 40, "prompt length (tokens, log scale)", 'text-anchor="middle" ' + GREY);
for (let rate = 0; rate <= rateMax; rate += rateMax / 4) svg += line(left.x, syP(rate), left.x + left.width, syP(rate), 'stroke="#eaeef2"') + text(left.x - 8, syP(rate) + 4, rate.toLocaleString("en-US"), 'text-anchor="end" ' + GREY);
for (const l of prefillLines) {
  svg += '<path d="' + l.points.map((p, i) => (i ? "L" : "M") + sxP(p.x).toFixed(1) + "," + syP(p.y).toFixed(1)).join("") + '" fill="none" stroke="' + COLORS[l.name] + '" stroke-width="2"/>';
  for (const p of l.points) svg += '<circle cx="' + sxP(p.x).toFixed(1) + '" cy="' + syP(p.y).toFixed(1) + '" r="3" fill="' + COLORS[l.name] + '"/>';
}

// Decode: tokens per second against sequence length.
const decodeLines = decode.map((d) => {
  const count = d.data.runs[0].length;
  const perToken = Array.from({ length: count }, (_, i) => median(d.data.runs.map((ms) => ms[i])));
  const points: { x: number; y: number }[] = [];
  for (let i = 1; i < count; i++) points.push({ x: d.data.promptTokens + i, y: 1000 / median(perToken.slice(Math.max(1, i - 4), i + 5)) });
  return { name: d.name, points };
});
const sxD = (x: number) => right.x + (x / 1024) * right.width;
const decodeMax = Math.ceil(Math.max(...decodeLines.flatMap((l) => l.points.map((p) => p.y))) / 40) * 40;
const syD = (rate: number) => right.top + right.height * (1 - rate / decodeMax);
svg += text(right.x, right.top - 28, "Decode: tokens per second", 'font-weight="600"') + text(right.x, right.top - 10, "KV cache on; the kernel named is the one used for the one-row matmuls", GREY + ' font-size="12"');
for (let x = 0; x <= 1000; x += 200) svg += line(sxD(x), right.top, sxD(x), right.top + right.height, 'stroke="#eaeef2"') + text(sxD(x), right.top + right.height + 18, String(x), 'text-anchor="middle" ' + GREY);
svg += text(right.x + right.width / 2, right.top + right.height + 40, "sequence length (tokens)", 'text-anchor="middle" ' + GREY);
for (let rate = 0; rate <= decodeMax; rate += decodeMax / 4) svg += line(right.x, syD(rate), right.x + right.width, syD(rate), 'stroke="#eaeef2"') + text(right.x - 8, syD(rate) + 4, String(rate), 'text-anchor="end" ' + GREY);
for (const l of decodeLines) svg += '<path d="' + l.points.map((p, i) => (i ? "L" : "M") + sxD(p.x).toFixed(1) + "," + syD(p.y).toFixed(1)).join("") + '" fill="none" stroke="' + COLORS[l.name] + '" stroke-width="2"/>\n';

// Values at each line's right end, nudged apart where lines end close together.
function endLabels(x: number, entries: { name: string; y: number; label: string }[]) {
  const placed = entries.map((e) => ({ ...e, y: e.y + 4 })).sort((u, v) => u.y - v.y);
  for (let i = 1; i < placed.length; i++) placed[i].y = Math.max(placed[i].y, placed[i - 1].y + 16);
  for (const e of placed) svg += text(x, e.y, e.label, 'font-weight="600" font-size="12" fill="' + COLORS[e.name] + '"');
}
endLabels(left.x + left.width + 8, prefillLines.map((l) => ({ name: l.name, y: syP(l.points[l.points.length - 1].y), label: l.name + " " + l.points[l.points.length - 1].ms.toFixed(0) + " ms" })));
endLabels(right.x + right.width + 8, decodeLines.map((l) => ({ name: l.name, y: syD(median(l.points.slice(-16).map((p) => p.y))), label: median(l.points.slice(-16).map((p) => p.y)).toFixed(0) + "/s" })));
decodeLines.forEach((l, i) => {
  svg += line(right.x + 14, right.top + 18 + i * 18, right.x + 38, right.top + 18 + i * 18, 'stroke="' + COLORS[l.name] + '" stroke-width="3"') + text(right.x + 46, right.top + 22 + i * 18, LABELS[l.name] + ", starts at " + median(l.points.slice(8, 24).map((p) => p.y)).toFixed(0) + "/s", 'font-size="12"');
});

const chrome = /Chrome\/(\d+)/.exec(kernels.gpu.userAgent)?.[1] ?? "?";
const powers = [...new Set([kernels, roofline, prefill, ...decode.map((d) => d.data)].flatMap((d) => [d.power, d.powerAfter]))].join(" / ");
const footer = [
  "MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB. " + powers + ". Headless Chrome " + chrome + ", WebGPU adapter " + kernels.gpu.adapter.vendor + " / " + kernels.gpu.adapter.architecture + ". Measured " + kernels.when.slice(0, 10) + ". fp32 throughout.",
  "Top: GPU time of single dispatches from timestamp queries, random data, the shapes 768 to 2304, 768 to 768, 768 to 3072, and 3072 to 768 added together. One row: every dispatch reads a different copy of the weights.",
  "Peak read: a kernel that only sums a buffer, best of 64 MB to 1 GB buffers and run lengths. Bottom left: one pass over a prompt until the last logits are read back, median of " + prefill.reps + ".",
  "Bottom right: greedy from an 8-token prompt to 1,000 new tokens, wall-clock per token after the logits readback, median of " + decode[0].data.runs.length + " runs, then a 9-token running median. Prefill kernel: blocked (naive for the naive line).",
];
footer.forEach((body, i) => (svg += text(40, 830 + i * 20, body, GREY + ' font-size="12"')));
svg += "\n</svg>\n";
writeFileSync(join(dir, "kernels.svg"), svg);

const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent('<body style="margin:0">' + svg + "</body>");
await page.screenshot({ path: join(dir, "kernels.png") });
await browser.close();
console.log("Wrote " + join(dir, "kernels.svg") + " and kernels.png");
for (const k of kernelBars) console.log(k.name.padEnd(18) + " many rows " + k.gmacPerSec.toFixed(0) + " GMAC/s, one row (cold) " + k.weightGBs.toFixed(1) + " GB/s");
console.log("Measured peak read: " + peak.toFixed(1) + " GB/s");
