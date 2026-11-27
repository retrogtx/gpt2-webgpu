// Draws docs/stage3b/others.svg (and a PNG of it) from the runs saved in docs/stage3b:
// where a cached decode step's time goes with the naive and with the fast layernorm and
// attention kernels, and what the fast ones do to prefill and to decode end to end.
//   pnpm chart
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import type { BreakdownBench, GenerateBench, PrefillBench } from "../src/pages/bench.ts";
import { root } from "./chrome.ts";

type Saved<T> = T & { when: string; power: string; powerAfter: string };
const dir = join(root, "docs", "stage3b");
const load = <T>(name: string) => JSON.parse(readFileSync(join(dir, name + "-headless.json"), "utf8")) as Saved<T>;
const breakdowns = [
  { name: "naive", data: load<BreakdownBench>("breakdown-split") },
  { name: "fast", data: load<BreakdownBench>("breakdown-split-fast") },
];
const prefill = load<PrefillBench>("prefill");
const decode = [
  { name: "naive", data: load<GenerateBench>("kv-cache-blocked-split-1000") },
  { name: "fast", data: load<GenerateBench>("kv-cache-blocked-split-fast-1000") },
];

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const W = 1320;
const H = 900;
const text = (x: number, y: number, body: string, attrs = "") => '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" ' + attrs + ">" + body + "</text>";
const line = (x1: number, y1: number, x2: number, y2: number, attrs: string) => '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" ' + attrs + "/>";
const GREY = 'fill="#57606a"';
let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + "\" font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" font-size=\"13\" fill=\"#1f2328\">\n";
svg += '<rect width="' + W + '" height="' + H + '" fill="#ffffff"/>\n';
svg += text(40, 38, "GPT-2 small on WebGPU: layernorm and attention kernels that share each row", 'font-size="20" font-weight="600"');
svg += text(40, 62, "KV cache on, blocked matmul for prefill, split matmul for decode. Naive: one invocation walks a whole row. Fast: a workgroup shares it, and attention is blocked for many rows.", GREY);

// Top: where one cached decode step goes.
const PARTS = [
  { name: "matmuls: reading the weights", color: "#0969da", match: (kernel: string) => kernel === "logits" || kernel.endsWith(".attn.c_attn") || kernel.endsWith(".attn") || kernel.endsWith(".mlp.c_fc") || kernel.endsWith(".mlp") },
  { name: "layernorm", color: "#bc4c00", match: (kernel: string) => kernel.endsWith("ln_1") || kernel.endsWith("ln_2") || kernel === "ln_f" },
  { name: "attention: scores, softmax, mix", color: "#8250df", match: (kernel: string) => kernel.endsWith(".attn.scores") || kernel.endsWith(".attn.probs") || kernel.endsWith(".attn.mix") },
  { name: "other kernels", color: "#57606a", match: () => true },
];
// Wall-clock milliseconds for each token of the generation runs, the median across runs.
const perToken = Object.fromEntries(decode.map((d) => [d.name, Array.from({ length: d.data.runs[0].length }, (_, i) => median(d.data.runs.map((ms) => ms[i])))]));
const steps = [16, 980].flatMap((cacheLength) =>
  breakdowns.map((b) => {
    const point = b.data.points.find((p) => p.cacheLength === cacheLength)!;
    const part = (profile: { name: string; ns: number }[]) => PARTS.map((_, i) => sum(profile.filter((p) => PARTS.findIndex((q) => q.match(p.name)) === i).map((p) => p.ns)) / 1e6);
    const parts = PARTS.map((_, i) => median(point.profiles.map((profile) => part(profile)[i])));
    // The whole step is what generation pays per token around this sequence length: a mean of
    // 32 tokens, because one token is timed to 0.1 ms. What is not inside a kernel is the
    // cost of 159 passes, submission, the readback, and picking the token in JavaScript.
    const at = cacheLength - decode[0].data.promptTokens;
    const window = perToken[b.name].slice(Math.max(1, at - 8), at + 24);
    const stepMs = sum(window) / window.length;
    return { label: b.name + " kernels, " + cacheLength + " positions cached", parts: [...parts, stepMs - sum(parts)], stepMs };
  }),
);
const colors = [...PARTS.map((p) => p.color), "#d0d7de"];
const names = [...PARTS.map((p) => p.name), "between and around the kernels"];
const barX = 300;
const barWidth = 780;
const barMax = Math.ceil(Math.max(...steps.map((s) => s.stepMs)));
svg += text(40, 100, "One cached decode step, milliseconds", 'font-weight="600"');
names.forEach((name, i) => {
  const x = [300, 500, 600, 810, 920][i];
  svg += '<rect x="' + x + '" y="89" width="14" height="14" fill="' + colors[i] + '"/>' + text(x + 20, 101, name, 'font-size="12"');
});
steps.forEach((step, i) => {
  const top = 120 + i * 38 + (i > 1 ? 14 : 0);
  svg += text(40, top + 17, step.label, 'font-size="12"');
  let x = barX;
  step.parts.forEach((ms, j) => {
    const width = (ms / barMax) * barWidth;
    svg += '<rect x="' + x.toFixed(1) + '" y="' + top + '" width="' + Math.max(0, width).toFixed(1) + '" height="24" fill="' + colors[j] + '"/>';
    if (width > 34) svg += text(x + width / 2, top + 17, ms.toFixed(2), 'text-anchor="middle" font-size="12" font-weight="600" fill="' + (j === 4 ? "#1f2328" : "#ffffff") + '"');
    x += width;
  });
  svg += text(x + 8, top + 17, step.stepMs.toFixed(2) + " ms, weights " + ((step.parts[0] / step.stepMs) * 100).toFixed(0) + "% of the step", 'font-weight="600" font-size="12"');
});
svg += "\n";

// Bottom row: end to end.
const panel = { top: 370, height: 370, width: 500 };
const left = { x: 90, ...panel };
const right = { x: 740, ...panel };
for (const p of [left, right]) svg += '<rect x="' + p.x + '" y="' + p.top + '" width="' + p.width + '" height="' + p.height + '" fill="none" stroke="#d0d7de"/>\n';
const LINE: Record<string, { color: string; dash: string }> = { naive: { color: "#d1242f", dash: "" }, fast: { color: "#1a7f37", dash: "" }, "naive matmul, naive": { color: "#d1242f", dash: ' stroke-dasharray="5 4"' }, "naive matmul, fast": { color: "#1a7f37", dash: ' stroke-dasharray="5 4"' } };

// Prefill: prompt tokens per second against prompt length, log x.
const prefillLines = prefill.configs.map((c) => {
  const [, matmul, others] = c.name.split("+");
  return { name: (matmul === "blocked" ? "" : "naive matmul, ") + (others ? "fast" : "naive"), points: prefill.lengths.map((length, i) => ({ x: length, y: length / (median(c.ms[i]) / 1000), ms: median(c.ms[i]) })) };
});
const xMinLog = Math.log2(Math.min(...prefill.lengths));
const xMaxLog = Math.log2(1024);
const sxP = (tokens: number) => left.x + ((Math.log2(tokens) - xMinLog) / (xMaxLog - xMinLog)) * left.width;
const rateMax = Math.ceil(Math.max(...prefillLines.flatMap((l) => l.points.map((p) => p.y))) / 4000) * 4000;
const syP = (rate: number) => left.top + left.height * (1 - rate / rateMax);
svg += text(left.x, left.top - 28, "Prefill: prompt tokens per second", 'font-weight="600"') + text(left.x, left.top - 10, "solid: blocked matmul; dashed: naive matmul; the label is the time for the longest prompt", GREY + ' font-size="12"');
for (const length of prefill.lengths) svg += line(sxP(length), left.top, sxP(length), left.top + left.height, 'stroke="#eaeef2"') + text(sxP(length), left.top + left.height + 18, String(length), 'text-anchor="middle" ' + GREY);
svg += text(left.x + left.width / 2, left.top + left.height + 40, "prompt length (tokens, log scale)", 'text-anchor="middle" ' + GREY);
for (let rate = 0; rate <= rateMax; rate += rateMax / 4) svg += line(left.x, syP(rate), left.x + left.width, syP(rate), 'stroke="#eaeef2"') + text(left.x - 8, syP(rate) + 4, rate.toLocaleString("en-US"), 'text-anchor="end" ' + GREY);
for (const l of prefillLines) {
  svg += '<path d="' + l.points.map((p, i) => (i ? "L" : "M") + sxP(p.x).toFixed(1) + "," + syP(p.y).toFixed(1)).join("") + '" fill="none" stroke="' + LINE[l.name].color + '" stroke-width="2"' + LINE[l.name].dash + "/>";
  for (const p of l.points) svg += '<circle cx="' + sxP(p.x).toFixed(1) + '" cy="' + syP(p.y).toFixed(1) + '" r="3" fill="' + LINE[l.name].color + '"/>';
}

// Decode: tokens per second against sequence length.
const decodeLines = decode.map((d) => {
  const ms = perToken[d.name];
  const points: { x: number; y: number }[] = [];
  // A 33-token running mean: single tokens are timed to 0.1 ms, which is coarse against a 3.6 ms step.
  for (let i = 17; i < ms.length - 16; i++) points.push({ x: d.data.promptTokens + i, y: 1000 / (sum(ms.slice(i - 16, i + 17)) / 33) });
  return { name: d.name, points };
});
const sxD = (x: number) => right.x + (x / 1024) * right.width;
const decodeMax = Math.ceil(Math.max(...decodeLines.flatMap((l) => l.points.map((p) => p.y))) / 80) * 80;
const syD = (rate: number) => right.top + right.height * (1 - rate / decodeMax);
svg += text(right.x, right.top - 28, "Decode: tokens per second", 'font-weight="600"') + text(right.x, right.top - 10, "split matmul for the one-row matmuls in both lines", GREY + ' font-size="12"');
for (let x = 0; x <= 1000; x += 200) svg += line(sxD(x), right.top, sxD(x), right.top + right.height, 'stroke="#eaeef2"') + text(sxD(x), right.top + right.height + 18, String(x), 'text-anchor="middle" ' + GREY);
svg += text(right.x + right.width / 2, right.top + right.height + 40, "sequence length (tokens)", 'text-anchor="middle" ' + GREY);
for (let rate = 0; rate <= decodeMax; rate += decodeMax / 4) svg += line(right.x, syD(rate), right.x + right.width, syD(rate), 'stroke="#eaeef2"') + text(right.x - 8, syD(rate) + 4, String(rate), 'text-anchor="end" ' + GREY);
for (const l of decodeLines) svg += '<path d="' + l.points.map((p, i) => (i ? "L" : "M") + sxD(p.x).toFixed(1) + "," + syD(p.y).toFixed(1)).join("") + '" fill="none" stroke="' + LINE[l.name].color + '" stroke-width="2"/>\n';

// Values at each line's right end, nudged apart where lines end close together.
function endLabels(x: number, entries: { name: string; y: number; label: string }[]) {
  const placed = entries.map((e) => ({ ...e, y: e.y + 4 })).sort((u, v) => u.y - v.y);
  for (let i = 1; i < placed.length; i++) placed[i].y = Math.max(placed[i].y, placed[i - 1].y + 16);
  for (const e of placed) svg += text(x, e.y, e.label, 'font-weight="600" font-size="12" fill="' + LINE[e.name].color + '"');
}
endLabels(left.x + left.width + 8, prefillLines.map((l) => ({ name: l.name, y: syP(l.points[l.points.length - 1].y), label: l.name.replace("naive matmul, ", "") + " " + l.points[l.points.length - 1].ms.toFixed(0) + " ms" })));
endLabels(right.x + right.width + 8, decodeLines.map((l) => ({ name: l.name, y: syD(l.points[l.points.length - 1].y), label: l.points[l.points.length - 1].y.toFixed(0) + "/s" })));
decodeLines.forEach((l, i) => {
  const y = right.top + right.height - 40 + i * 18;
  svg += line(right.x + 14, y - 4, right.x + 38, y - 4, 'stroke="' + LINE[l.name].color + '" stroke-width="3"') + text(right.x + 46, y, l.name + " layernorm and attention kernels, starts at " + l.points[0].y.toFixed(0) + "/s", 'font-size="12"');
});

const any = breakdowns[0].data;
const chrome = /Chrome\/(\d+)/.exec(any.gpu.userAgent)?.[1] ?? "?";
const powers = [...new Set([...breakdowns.map((b) => b.data), prefill, ...decode.map((d) => d.data)].flatMap((d) => [d.power, d.powerAfter]))].join(" / ");
const footer = [
  "MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB. " + powers + ". Headless Chrome " + chrome + ", WebGPU adapter " + any.gpu.adapter.vendor + " / " + any.gpu.adapter.architecture + ". Measured " + any.when.slice(0, 10) + " in one session. fp32 throughout.",
  "Top: GPU time of each kernel from timestamp queries, median of 8 profiled steps; the bar's length is the wall-clock time per token in the generation runs around that length (mean of 32 tokens).",
  "Bottom left: one pass over a prompt until the last logits are read back, median of " + prefill.reps + ". Bottom right: greedy from an 8-token prompt to 1,000 new tokens, wall-clock per token",
  "after the logits readback, median of " + decode[0].data.runs.length + " runs, then a 33-token running mean.",
];
footer.forEach((body, i) => (svg += text(40, 812 + i * 20, body, GREY + ' font-size="12"')));
svg += "\n</svg>\n";
writeFileSync(join(dir, "others.svg"), svg);

const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent('<body style="margin:0">' + svg + "</body>");
await page.screenshot({ path: join(dir, "others.png") });
await browser.close();
console.log("Wrote " + join(dir, "others.svg") + " and others.png");
for (const step of steps) console.log(step.label.padEnd(44) + " step " + step.stepMs.toFixed(2) + " ms: " + step.parts.map((ms, i) => names[i] + " " + ms.toFixed(2)).join(", "));
