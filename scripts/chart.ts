// Draws docs/stage2/kv-cache.svg (and a PNG of it) from the three 1000-token benchmark
// runs in docs/stage2: baseline, last-position logits, and KV cache.
//   pnpm chart
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import type { GenerateBench } from "../src/pages/bench.ts";
import { root } from "./chrome.ts";

type Saved = GenerateBench & { when: string; power: string; headed: boolean };
const dir = join(root, "docs", "stage2");
const load = (name: string) => JSON.parse(readFileSync(join(dir, `${name}-1000-headless.json`), "utf8")) as Saved;
const series = [
  { label: "Baseline: no cache, logits for every position", color: "#d1242f", data: load("baseline") },
  { label: "No cache, logits for the last position only", color: "#9a6700", data: load("last") },
  { label: "KV cache", color: "#1a7f37", data: load("kv-cache") },
];

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];

// One point per decode token: x is the sequence length it was predicted from, y its
// milliseconds (median across runs, then a 9-token running median to remove single spikes).
const lines = series.map((s) => {
  const count = s.data.runs[0].length;
  const perToken = Array.from({ length: count }, (_, i) => median(s.data.runs.map((ms) => ms[i])));
  const points: { x: number; ms: number }[] = [];
  for (let i = 1; i < count; i++) points.push({ x: s.data.promptTokens + i, ms: median(perToken.slice(Math.max(1, i - 4), i + 5)) });
  return { ...s, points };
});

const W = 1320;
const H = 640;
const panel = { top: 110, height: 380, width: 520 };
const left = { x: 80, ...panel };
const right = { x: 720, ...panel };
const xMax = 1024;
const sx = (p: typeof left, x: number) => p.x + (x / xMax) * p.width;

const rates = lines.flatMap((l) => l.points.map((p) => 1000 / p.ms));
const logMin = Math.floor(Math.log10(Math.min(...rates)));
const logMax = Math.ceil(Math.log10(Math.max(...rates)));
const syRate = (rate: number) => left.top + left.height * (1 - (Math.log10(rate) - logMin) / (logMax - logMin));
const msMax = Math.ceil(Math.max(...lines.flatMap((l) => l.points.map((p) => p.ms))) / 200) * 200;
const syMs = (ms: number) => right.top + right.height * (1 - ms / msMax);

const path = (points: { x: number; y: number }[]) => points.map((p, i) => `${i ? "L" : "M"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join("");
const text = (x: number, y: number, body: string, attrs = "") => `<text x="${x}" y="${y}" ${attrs}>${body}</text>`;

let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="13" fill="#1f2328">
<rect width="${W}" height="${H}" fill="#ffffff"/>
${text(40, 38, "GPT-2 small on WebGPU: what the KV cache changes", 'font-size="20" font-weight="600"')}
`;
lines.forEach((l, i) => {
  const x = 40 + i * 400;
  svg += `<line x1="${x}" y1="66" x2="${x + 28}" y2="66" stroke="${l.color}" stroke-width="3"/>${text(x + 36, 70, l.label)}\n`;
});

for (const p of [left, right]) {
  svg += `<rect x="${p.x}" y="${p.top}" width="${p.width}" height="${p.height}" fill="none" stroke="#d0d7de"/>\n`;
  for (let x = 0; x <= 1000; x += 200) {
    svg += `<line x1="${sx(p, x)}" y1="${p.top}" x2="${sx(p, x)}" y2="${p.top + p.height}" stroke="#eaeef2"/>${text(sx(p, x), p.top + p.height + 18, String(x), 'text-anchor="middle" fill="#57606a"')}\n`;
  }
  svg += text(p.x + p.width / 2, p.top + p.height + 40, "sequence length (tokens)", 'text-anchor="middle" fill="#57606a"');
}
svg += text(left.x, left.top - 12, "Decode tokens per second (log scale)", 'font-weight="600"');
svg += text(right.x, right.top - 12, "Milliseconds per token", 'font-weight="600"');
for (let e = logMin; e <= logMax; e++) {
  for (const m of [1, 2, 5]) {
    const rate = m * 10 ** e;
    if (rate > 10 ** logMax) continue;
    svg += `<line x1="${left.x}" y1="${syRate(rate)}" x2="${left.x + left.width}" y2="${syRate(rate)}" stroke="#eaeef2"/>${text(left.x - 8, syRate(rate) + 4, String(rate), 'text-anchor="end" fill="#57606a"')}\n`;
  }
}
for (let ms = 0; ms <= msMax; ms += msMax / 4) {
  svg += `<line x1="${right.x}" y1="${syMs(ms)}" x2="${right.x + right.width}" y2="${syMs(ms)}" stroke="#eaeef2"/>${text(right.x - 8, syMs(ms) + 4, String(ms), 'text-anchor="end" fill="#57606a"')}\n`;
}
for (const l of lines) {
  svg += `<path d="${path(l.points.map((p) => ({ x: sx(left, p.x), y: syRate(1000 / p.ms) })))}" fill="none" stroke="${l.color}" stroke-width="2"/>\n`;
  svg += `<path d="${path(l.points.map((p) => ({ x: sx(right, p.x), y: syMs(p.ms) })))}" fill="none" stroke="${l.color}" stroke-width="2"/>\n`;
}
// Each line's value at the end (the median of its last 16 tokens) is written beside the
// panel, nudged apart where two lines end close together.
const ends = lines.map((l) => ({ color: l.color, ms: median(l.points.slice(-16).map((p) => p.ms)) }));
const endLabels = (p: typeof left, y: (ms: number) => number, label: (ms: number) => string) => {
  const placed = ends.map((e) => ({ ...e, y: y(e.ms) + 4 })).sort((u, v) => u.y - v.y);
  for (let i = 1; i < placed.length; i++) placed[i].y = Math.max(placed[i].y, placed[i - 1].y + 17);
  for (const e of placed) svg += text(p.x + p.width + 8, e.y, label(e.ms), `fill="${e.color}" font-weight="600"`);
};
endLabels(left, (ms) => syRate(1000 / ms), (ms) => `${(1000 / ms).toFixed(ms > 100 ? 2 : 1)}/s`);
endLabels(right, syMs, (ms) => `${ms.toFixed(0)} ms`);

const any = series[0].data;
const chrome = /Chrome\/(\d+)/.exec(any.gpu.userAgent)?.[1] ?? "?";
const footer = [
  `MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB. ${[...new Set(series.map((s) => s.data.power))].join(" / ")}. Headless Chrome ${chrome}, WebGPU adapter ${any.gpu.adapter.vendor} / ${any.gpu.adapter.architecture}. Measured ${any.when.slice(0, 10)}.`,
  `Prompt of ${any.promptTokens} tokens, greedy decoding to 1,000 new tokens, fp32, naive matmul. Runs: ${series.map((s) => `${s.data.options.kvCache ? "KV cache" : s.data.options.logits === "all" ? "baseline" : "last-position"} ${s.data.runs.length}`).join(", ")}.`,
  "Each point is one token: wall-clock time from starting its pass to holding the sampled id after the logits readback; median across runs, then a 9-token running median.",
];
footer.forEach((line, i) => (svg += text(40, 572 + i * 20, line, 'fill="#57606a" font-size="12"')));
svg += "\n</svg>\n";
writeFileSync(join(dir, "kv-cache.svg"), svg);

const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent(`<body style="margin:0">${svg}</body>`);
await page.screenshot({ path: join(dir, "kv-cache.png") });
await browser.close();
console.log(`Wrote ${join(dir, "kv-cache.svg")} and kv-cache.png`);
for (const l of lines) {
  const at = (x: number) => l.points.find((p) => p.x === x)!.ms;
  console.log(`${l.label}: ${[16, 100, 250, 500, 750, 1000].map((x) => `${x}: ${at(x).toFixed(1)} ms (${(1000 / at(x)).toFixed(2)}/s)`).join("  ")}`);
}
