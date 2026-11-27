// Speed measurements in real Chrome on this machine's GPU.
//   pnpm bench                              generation, baseline (logits for every position, no cache)
//   pnpm bench --config last                generation, logits for the last position only
//   pnpm bench --config kv-cache            generation with the KV cache
//   pnpm bench --tokens 1000 --runs 1       how far and how many times (default 256 tokens, 3 runs)
//   pnpm bench --mode prefill               one pass over prompts of several lengths, all three configurations
//   pnpm bench --mode breakdown             where the time of a cached decode step goes
//   pnpm bench --headed                     visible Chrome window
//
// Time is wall-clock (performance.now) around each pass: from starting it to holding the
// result after the logits were read back from the GPU, so work is only counted once it has
// finished. The breakdown also uses GPU timestamp queries, and starts Chrome with
// --enable-webgpu-developer-features so those are not rounded to 100 microseconds.
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { BenchReport, BreakdownBench, GenerateBench, PrefillBench } from "../src/pages/bench.ts";
import { assertRealGpu, describeGpu, headed, pageResult, root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf(`--${name}`);
  return at === -1 ? fallback : process.argv[at + 1];
};
const CONFIGS: Record<string, string> = { baseline: "logits=all&kv=0", last: "logits=last&kv=0", "kv-cache": "logits=last&kv=1" };
const mode = arg("mode", "generate");
const config = arg("config", "baseline");
const tokens = Number(arg("tokens", "256"));
const runs = Number(arg("runs", "3"));
if (!(config in CONFIGS)) throw new Error(`Unknown --config ${config}; use one of ${Object.keys(CONFIGS).join(", ")}`);

// macOS power state changes GPU speed a lot, so it is recorded with every result.
function powerState(): string {
  if (process.platform !== "darwin") return "unknown (not macOS)";
  try {
    const source = /'(.+?)'/.exec(execFileSync("pmset", ["-g", "batt"], { encoding: "utf8" }))?.[1] ?? "unknown source";
    const powerMode = /^\s*powermode\s+(\d)/m.exec(execFileSync("pmset", ["-g"], { encoding: "utf8" }))?.[1];
    return `${source}, ${powerMode === "1" ? "Low Power Mode ON" : powerMode === "2" ? "High Power Mode" : "Low Power Mode off"}`;
  } catch {
    return "unknown";
  }
}
const power = powerState();

const url = mode === "generate" ? `bench.html?run=1&${CONFIGS[config]}&tokens=${tokens}&runs=${runs}` : `bench.html?mode=${mode}${process.argv.includes("--lengths") ? `&lengths=${arg("lengths", "")}` : ""}`;
const report = await withPage(url, (page) => pageResult<BenchReport>(page, "__bench", 3_600_000), { args: mode === "breakdown" ? ["--enable-webgpu-developer-features"] : [] });
assertRealGpu(report.gpu);
const powerAfter = powerState();

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const pad = (value: string | number, width: number) => String(value).padStart(width);

console.log(`Adapter: ${describeGpu(report.gpu)}`);
console.log(`Browser: ${report.gpu.userAgent} (${headed ? "headed" : "headless"})`);
console.log(`Power: ${power}${powerAfter === power ? "" : ` at the start, ${powerAfter} at the end`}`);

function printGenerate(r: GenerateBench) {
  console.log(`Engine: matmul=${r.options.matmul}, logits=${r.options.logits}, KV cache ${r.options.kvCache ? "on" : "off"}, fp32`);
  console.log(`Prompt: ${JSON.stringify(r.prompt)} (${r.promptTokens} tokens), greedy, ${tokens} new tokens, ${runs} run(s), median across runs`);
  console.log(r.matchesReference === null ? "Reference check: no reference found" : `Reference check: first ${r.referenceTokensChecked} tokens ${r.matchesReference ? "match" : "DO NOT MATCH"} PyTorch greedy`);
  const prefill = r.runs.map((ms) => ms[0]);
  console.log(`\nPrefill (the ${r.promptTokens}-token prompt to the first token): ${median(prefill).toFixed(1)} ms (range ${Math.min(...prefill).toFixed(1)}-${Math.max(...prefill).toFixed(1)})`);
  console.log("Decode (every token after the first):");
  console.log(`${pad("new tokens", 10)} ${pad("final seq len", 13)} ${pad("decode tok/s", 12)} ${pad("range across runs", 18)} ${pad("overall tok/s", 13)} ${pad("ms/token at that length", 24)}`);
  const checkpoints = [16, 32, 64, 128, 256, 512, 768, 1000].filter((n) => n <= tokens);
  const rows = checkpoints.map((n) => {
    const decodePerRun = r.runs.map((ms) => (n - 1) / (sum(ms.slice(1, n)) / 1000));
    const overallPerRun = r.runs.map((ms) => n / (sum(ms.slice(0, n)) / 1000));
    // Cost of one token at this sequence length: the median over the last 8 tokens before the checkpoint.
    const msAtLength = median(r.runs.map((ms) => median(ms.slice(n - 8, n))));
    console.log(`${pad(n, 10)} ${pad(r.promptTokens + n, 13)} ${pad(median(decodePerRun).toFixed(2), 12)} ${pad(`${Math.min(...decodePerRun).toFixed(2)}-${Math.max(...decodePerRun).toFixed(2)}`, 18)} ${pad(median(overallPerRun).toFixed(2), 13)} ${pad(msAtLength.toFixed(2), 24)}`);
    return { newTokens: n, finalSeqLen: r.promptTokens + n, decodeTokensPerSec: median(decodePerRun), decodeTokensPerSecPerRun: decodePerRun, overallTokensPerSec: median(overallPerRun), msPerTokenAtLength: msAtLength };
  });
  return { file: `${config}-${tokens}`, summary: { prefillMs: median(prefill), prefillMsPerRun: prefill, decode: rows } };
}

function printPrefill(r: PrefillBench) {
  console.log(`One pass over a prompt, ${r.reps} repetitions each, median ms (prompt tokens/sec). The pass ends when the last position's logits are read back.`);
  console.log(`${pad("prompt tokens", 13)} ${r.configs.map((c) => pad(c.name, 24)).join(" ")}`);
  const rows = r.lengths.map((length, i) => {
    const cells = r.configs.map((c) => ({ name: c.name, ms: median(c.ms[i]), min: Math.min(...c.ms[i]), max: Math.max(...c.ms[i]) }));
    console.log(`${pad(length, 13)} ${cells.map((c) => pad(`${c.ms.toFixed(1)} ms (${(length / (c.ms / 1000)).toFixed(0)}/s)`, 24)).join(" ")}`);
    return { promptTokens: length, cells };
  });
  return { file: "prefill", summary: rows };
}

function kernelGroup(name: string): string {
  if (name === "logits") return "output head matmul (768 -> 50257)";
  if (name === "emb") return "embedding";
  if (name.endsWith("ln_1") || name.endsWith("ln_2") || name === "ln_f") return "layernorm";
  if (name.endsWith(".attn.c_attn")) return "QKV projection matmul (768 -> 2304)";
  if (name.endsWith(".attn.kv_append")) return "cache append";
  if (name.endsWith(".attn.scores")) return "attention scores over cached keys";
  if (name.endsWith(".attn.probs")) return "attention softmax";
  if (name.endsWith(".attn.mix")) return "attention mix over cached values";
  if (name.endsWith(".attn")) return "attention output matmul (768 -> 768)";
  if (name.endsWith(".mlp.c_fc")) return "MLP matmul 1 (768 -> 3072)";
  if (name.endsWith(".mlp.act")) return "GELU";
  if (name.endsWith(".mlp")) return "MLP matmul 2 (3072 -> 768)";
  return "residual add";
}

function printBreakdown(r: BreakdownBench) {
  console.log(`Engine: KV cache on, logits=last, matmul=${r.options.matmul}, fp32. Greedy from the 8-token prompt. ${r.dispatchesPerStep} dispatches per decode step.`);
  console.log(`Weights read per decode step: ${(r.weightBytesPerToken / 1e6).toFixed(1)} MB. Cached keys and values read per step: ${(r.cacheBytesPerPosition / 1e3).toFixed(1)} kB per cached position.`);
  console.log(`No kernels at all: logits readback alone ${median(r.readbackOnlyMs).toFixed(2)} ms; empty submit to onSubmittedWorkDone ${median(r.emptySubmitMs).toFixed(2)} ms (medians of ${r.readbackOnlyMs.length}).`);
  const groupNames = [...new Set(r.points[0].profiles[0].map((p) => kernelGroup(p.name)))];
  const points = r.points.map((point) => {
    const stepMs = median(point.stepMs);
    const tokensPerSec = 1000 / stepMs;
    const gpuSumMs = median(point.profiles.map((profile) => sum(profile.map((p) => p.ns)) / 1e6));
    const groups = groupNames.map((name) => ({
      name,
      dispatches: point.profiles[0].filter((p) => kernelGroup(p.name) === name).length,
      ms: median(point.profiles.map((profile) => sum(profile.filter((p) => kernelGroup(p.name) === name).map((p) => p.ns)) / 1e6)),
    }));
    return {
      cacheLength: point.cacheLength,
      stepMs,
      tokensPerSec,
      encodeMs: median(point.encodeMs),
      waitMs: median(point.waitMs),
      emptyStepMs: median(point.emptyStepMs),
      emptyEncodeMs: median(point.emptyEncodeMs),
      gpuSpanMs: median(point.gpuSpanNs) / 1e6,
      gpuSumMs,
      groups,
      weightBandwidthGBs: (r.weightBytesPerToken * tokensPerSec) / 1e9,
      totalBandwidthGBs: ((r.weightBytesPerToken + r.cacheBytesPerPosition * point.cacheLength) * tokensPerSec) / 1e9,
    };
  });
  const row = (label: string, value: (p: (typeof points)[number]) => string) => console.log(`${label.padEnd(46)} ${points.map((p) => pad(value(p), 10)).join(" ")}`);
  console.log("");
  row("positions already in the cache", (p) => String(p.cacheLength));
  row("decode step, wall-clock ms", (p) => p.stepMs.toFixed(2));
  row("  = tokens/sec", (p) => p.tokensPerSec.toFixed(1));
  row("  JavaScript: uniform writes, encode, submit", (p) => p.encodeMs.toFixed(2));
  row("  waiting for the logits readback", (p) => p.waitMs.toFixed(2));
  row("same step with every dispatch emptied, ms", (p) => p.emptyStepMs.toFixed(2));
  row("GPU: first kernel start to last kernel end", (p) => p.gpuSpanMs.toFixed(2));
  row("GPU: sum of the kernels' own time", (p) => p.gpuSumMs.toFixed(2));
  for (const name of groupNames) row(`    ${name} (x${points[0].groups.find((g) => g.name === name)!.dispatches})`, (p) => p.groups.find((g) => g.name === name)!.ms.toFixed(3));
  row("weights read: GB/s (weights x tokens/sec)", (p) => p.weightBandwidthGBs.toFixed(1));
  row("weights + cached keys and values: GB/s", (p) => p.totalBandwidthGBs.toFixed(1));
  return { file: "breakdown", summary: points };
}

const printed = report.mode === "generate" ? printGenerate(report) : report.mode === "prefill" ? printPrefill(report) : printBreakdown(report);
const dir = join(root, "bench-results");
mkdirSync(dir, { recursive: true });
const file = join(dir, `${printed.file}-${headed ? "headed" : "headless"}.json`);
writeFileSync(file, JSON.stringify({ when: new Date().toISOString(), headed, power, powerAfter, summary: printed.summary, ...report }, null, 1));
console.log(`\nWrote ${file}`);
if (report.mode === "generate" && report.matchesReference === false) process.exit(1);
