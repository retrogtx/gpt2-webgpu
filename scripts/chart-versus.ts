// Draws docs/comparison/comparison.svg (and a PNG of it) from the runs pnpm versus saved in
// docs/comparison/results.json, and prints the tables of docs/comparison.md.
//   pnpm versus:chart
//   pnpm versus:chart --in bench-results/versus-try.json     another file; the chart goes beside it
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { chromium } from "playwright-core";
import { root } from "./chrome.ts";
import type { SavedConfig, VersusResults } from "./versus.ts";

const at = process.argv.indexOf("--in");
const input = join(root, at === -1 ? "docs/comparison/results.json" : process.argv[at + 1]);
const results: VersusResults = JSON.parse(readFileSync(input, "utf8"));

interface Stat {
  median: number;
  min: number;
  max: number;
}
const stat = (values: number[]): Stat => ({ median: [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)], min: Math.min(...values), max: Math.max(...values) });
const [short, long] = results.prompts;

// Per configuration and prompt: time to the first token, decode rate over the tokens after it,
// and how many leading tokens equal PyTorch's in the worst run.
function measured(config: SavedConfig, prompt: string) {
  const runs = results.runs.filter((r) => r.config === config.name && r.prompt === prompt);
  const own = runs.filter((r) => r.own);
  return {
    runs: runs.length,
    firstMs: stat(runs.map((r) => r.tokenMs[0])),
    decode: stat(runs.map((r) => (r.tokenMs.length - 1) / ((r.tokenMs.at(-1)! - r.tokenMs[0]) / 1000))),
    same: Math.min(...runs.map((r) => r.same)),
    ownPromptMs: own.length ? stat(own.map((r) => r.own!.promptMs)).median : null,
    ownDecode: own.length ? stat(own.map((r) => (r.own!.predictedTokens - 1) / (r.own!.predictedMs / 1000))).median : null,
  };
}
const rows = results.configs.map((config) => ({ config, short: measured(config, short.name), long: measured(config, long.name) }));

const n = (value: number) => (value >= 100 ? value.toFixed(0) : value >= 10 ? value.toFixed(1) : value.toFixed(2));
const range = (s: Stat) => n(s.median) + " (" + n(s.min) + " to " + n(s.max) + ")";
const agree = (same: number, of: number) => (same === of ? "all " + of : same + " of " + of);
console.log("| Engine | Runs on | Weights | Decode, tokens/sec | First token, ms | Decode at 1,000 tokens of context, tokens/sec | Prefill of 1,000 tokens, ms | Prompt tokens/sec | Same tokens as PyTorch |");
console.log("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |");
for (const row of [...rows].sort((a, b) => b.short.decode.median - a.short.decode.median)) {
  console.log("| " + [row.config.label, row.config.where, row.config.precision, range(row.short.decode), n(row.short.firstMs.median), range(row.long.decode), range(row.long.firstMs), (long.promptTokens / (row.long.firstMs.median / 1000)).toFixed(0), agree(row.short.same, short.newTokens) + "; " + agree(row.long.same, long.newTokens)].join(" | ") + " |");
}
const withOwn = rows.filter((row) => row.short.ownDecode !== null);
if (withOwn.length) {
  console.log("\n| llama.cpp | Decode: measured here | Decode: its own timing | Prefill of 1,000 tokens: measured here, ms | Its own timing, ms |");
  console.log("| --- | ---: | ---: | ---: | ---: |");
  for (const row of withOwn) console.log("| " + [row.config.where + ", " + row.config.precision, n(row.short.decode.median), n(row.short.ownDecode!), n(row.long.firstMs.median), n(row.long.ownPromptMs!)].join(" | ") + " |");
}
console.log("\nVersions: " + [...new Set(results.configs.flatMap((c) => Object.entries(c.versions ?? {}).map(([name, version]) => name + " " + version)))].join(", "));
const before = results.runs.map((r) => r.before);
console.log("Conditions: " + [...new Set(before.map((b) => b.power + (b.lowPowerMode ? ", Low Power Mode ON" : ", Low Power Mode off")))].join(" / ") + "; idle before each configuration " + Math.min(...before.map((b) => b.idle)).toFixed(0) + "% to " + Math.max(...before.map((b) => b.idle)).toFixed(0) + "%. " + results.rounds + " rounds of " + results.runsPerRound + " runs, " + results.started.slice(0, 16) + " to " + results.finished.slice(11, 16) + " UTC.");

// The chart: one group per engine and place, one bar per precision.
const bits = (precision: string) => (/32/.test(precision) ? 32 : /16/.test(precision) ? 16 : 8);
const likeForLike = rows.filter((row) => !row.config.name.endsWith("naive") && !row.config.name.endsWith("speculative"));
const groups = [...new Set(likeForLike.map((row) => row.config.label + "|" + row.config.where))]
  .map((key) => ({ label: key.split("|")[0], where: key.split("|")[1], bars: likeForLike.filter((row) => row.config.label + "|" + row.config.where === key).sort((a, b) => bits(b.config.precision) - bits(a.config.precision)) }))
  .sort((a, b) => Math.max(...b.bars.map((bar) => bar.short.decode.median)) - Math.max(...a.bars.map((bar) => bar.short.decode.median)));

const PAPER = "#f5f2ea";
const INK = "#1d1c1a";
const INK2 = "#57534b";
const INK3 = "#8a857b";
const RULE = "#e2dccf";
const SHADES = { ours: { 32: "#c2552d", 16: "#d98866", 8: "#ebb9a3" }, other: { 32: "#3f3c37", 16: "#827c72", 8: "#bdb6a8" } };
const SERIF = "ui-serif, 'New York', 'Iowan Old Style', Charter, Georgia, serif";
const W = 1400;
const LEFT = { x: 250, width: 560 };
const RIGHT = { x: 960, width: 330 };
const BAR = 17;
const text = (x: number, y: number, body: string, attrs = "") => '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" ' + attrs + ">" + body + "</text>";
const rect = (x: number, y: number, width: number, height: number, attrs: string) => '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + Math.max(width, 1).toFixed(1) + '" height="' + height + '" ' + attrs + "/>";
const line = (x1: number, y1: number, x2: number, y2: number, attrs: string) => '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" ' + attrs + "/>";

const decodeMax = Math.max(...rows.map((row) => row.short.decode.max)) * 1.04;
const prefillRate = (row: (typeof rows)[number]) => long.promptTokens / (row.long.firstMs.median / 1000);
const prefillMax = Math.max(...rows.map(prefillRate)) * 1.04;
let body = "";
let y = 168;
function bar(row: (typeof rows)[number], outlined: boolean) {
  const shade = SHADES[row.config.engine === "ours" ? "ours" : "other"][bits(row.config.precision) as 32 | 16 | 8];
  const fill = outlined ? 'fill="none" stroke="' + shade + '" stroke-width="1.5" stroke-dasharray="4 3"' : 'fill="' + shade + '"';
  const width = (row.short.decode.median / decodeMax) * LEFT.width;
  body += rect(LEFT.x, y, width, BAR, fill + ' rx="2"');
  body += line(LEFT.x + (row.short.decode.min / decodeMax) * LEFT.width, y + BAR / 2, LEFT.x + (row.short.decode.max / decodeMax) * LEFT.width, y + BAR / 2, 'stroke="' + INK + '" stroke-width="1" opacity="0.55"');
  body += text(LEFT.x + (row.short.decode.max / decodeMax) * LEFT.width + 8, y + 13, n(row.short.decode.median), 'font-weight="600" font-size="13"') + text(LEFT.x + (row.short.decode.max / decodeMax) * LEFT.width + 8 + n(row.short.decode.median).length * 8 + 6, y + 13, row.config.precision, 'font-size="11" fill="' + INK3 + '"');
  const rate = prefillRate(row);
  body += rect(RIGHT.x, y, (rate / prefillMax) * RIGHT.width, BAR, fill + ' rx="2"');
  body += text(RIGHT.x + (rate / prefillMax) * RIGHT.width + 8, y + 13, n(row.long.firstMs.median) + " ms", 'font-size="12" fill="' + INK2 + '"');
  y += BAR + 3;
}
const special = (name: string) => rows.filter((row) => row.config.name.endsWith(name));
const sections = [
  ...groups.map((group) => ({ ...group, outlined: false })),
  { label: "", where: "", bars: [], outlined: false },
  { label: "+ speculative decoding", where: "pays only where text repeats, as here", bars: special("speculative"), outlined: true },
  { label: "naive baseline", where: "where this engine started", bars: special("naive"), outlined: false },
].filter((section) => section.bars.length || !section.label);
for (const group of sections) {
  if (!group.label) {
    body += line(40, y, W - 40, y, 'stroke="' + RULE + '"') + text(40, y + 24, "NOT LIKE FOR LIKE", 'font-size="11" font-weight="600" fill="' + INK3 + '" letter-spacing="0.8"');
    y += 40;
    continue;
  }
  const mine = group.bars[0].config.engine === "ours";
  body += text(LEFT.x - 16, y + 14, group.label, 'text-anchor="end" font-size="15" font-weight="600"' + (mine ? ' fill="#9e3f1c"' : ""));
  body += text(LEFT.x - 16, y + 31, group.where, 'text-anchor="end" font-size="12" fill="' + INK3 + '"');
  const top = y;
  for (const row of group.bars) bar(row, group.outlined);
  y = Math.max(y, top + 38) + 13;
}
y += 6;

const wrong = rows.filter((row) => bits(row.config.precision) === 32 && (row.short.same < short.newTokens || row.long.same < long.newTokens));
const powers = [...new Set(before.map((b) => (b.power === "AC Power" ? "AC power" : "BATTERY") + (b.lowPowerMode ? ", LOW POWER MODE ON" : ", Low Power Mode off")))].join(" / ");
const footer = [
  results.machine + ". " + powers + ". Measured " + results.started.slice(0, 10) + ".",
  results.rounds + " rounds of " + results.runsPerRound + " runs with the engines interleaved; bars are medians, whiskers the full range.",
  "Left: greedy decoding from an " + short.promptTokens + "-token prompt, " + short.newTokens + " new tokens; the rate over every token after the first. Right: time to the first token of a " + long.promptTokens.toLocaleString("en-US") + "-token prompt.",
  "Every clock starts when the engine is handed token ids and stops as each new id comes back. " + (wrong.length ? "NOT PyTorch's tokens at 32 bits: " + wrong.map((row) => row.config.name).join(", ") + "." : "Every 32-bit row reproduces PyTorch's tokens exactly.") + " Table and method: docs/comparison.md.",
];
const H = y + footer.length * 19 + 22;
let svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" width="' + W + '" height="' + H + "\" font-family=\"-apple-system, BlinkMacSystemFont, 'SF Pro Text', system-ui, 'Segoe UI', sans-serif\" font-size=\"13\" fill=\"" + INK + '">\n';
svg += rect(0, 0, W, H, 'fill="' + PAPER + '"');
svg += text(40, 52, "GPT-2 small on one Mac: this engine against the others", 'font-family="' + SERIF + '" font-size="28"');
svg += text(40, 80, "The same weights, the same prompts, greedy decoding, KV cache on. Longer bars are faster.", 'font-size="15" fill="' + INK2 + '"');
svg += text(LEFT.x, 128, "Decode: tokens per second", 'font-size="15" font-weight="600"');
svg += text(RIGHT.x, 128, "Prefill: a " + long.promptTokens.toLocaleString("en-US") + "-token prompt", 'font-size="15" font-weight="600"');
svg += text(RIGHT.x, 147, "bar: prompt tokens per second; label: time to the first token", 'font-size="12" fill="' + INK3 + '"');
(["32-bit floats", "16-bit floats", "8-bit integers"] as const).forEach((name, i) => {
  const x = LEFT.x + i * 150;
  const key = ([32, 16, 8] as const)[i];
  svg += rect(x, 137, 12, 12, 'fill="' + SHADES.ours[key] + '"') + rect(x + 14, 137, 12, 12, 'fill="' + SHADES.other[key] + '"') + text(x + 32, 147, name, 'font-size="12" fill="' + INK2 + '"');
});
svg += body;
footer.forEach((row, i) => (svg += text(40, H - 22 - (footer.length - 1 - i) * 19, row, 'font-size="12" fill="' + INK2 + '"')));
svg += "\n</svg>\n";
const target = join(dirname(input), "comparison");
writeFileSync(target + ".svg", svg);
const browser = await chromium.launch({ channel: "chrome" });
const page = await (await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2 })).newPage();
await page.setContent('<body style="margin:0">' + svg + "</body>");
await page.screenshot({ path: target + ".png" });
await browser.close();
console.log("\nWrote " + target + ".svg and comparison.png");
