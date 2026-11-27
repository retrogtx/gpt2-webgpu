// Speed measurements in real Chrome on this machine's GPU.
//   pnpm bench                              generation, baseline (logits for every position, no cache)
//   pnpm bench --config last                generation, logits for the last position only
//   pnpm bench --config kv-cache            generation with the KV cache
//   pnpm bench --tokens 1000 --runs 1       how far and how many times (default 256 tokens, 3 runs)
//   pnpm bench --mode prefill               one pass over prompts of several lengths, all three configurations
//   pnpm bench --mode breakdown             where the time of a cached decode step goes
//   pnpm bench --mode quality               what each weight precision does to memory and to the output
//   pnpm bench --precision fp16             weights stored as fp16, int8, int8-mixed, or int8-tensor (needs --matmul blocked --matvec split)
//   pnpm bench --headed                     visible Chrome window
//
// Time is wall-clock (performance.now) around each pass: from starting it to holding the
// result after the logits were read back from the GPU, so work is only counted once it has
// finished. The breakdown also uses GPU timestamp queries, and starts Chrome with
// --enable-webgpu-developer-features so those are not rounded to 100 microseconds.
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { KernelBench, RooflineBench } from "../src/bench/kernel-lab.ts";
import type { BenchReport, BreakdownBench, GenerateBench, PrefillBench, QualityBench } from "../src/pages/bench.ts";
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

// Options that are passed straight to the page when given.
const passed = ["lengths", "kernels", "rows", "shapes", "mb", "configs", "matmul", "matvec", "others", "reps", "precision", "precisions"].filter((name) => process.argv.includes(`--${name}`)).map((name) => `&${name}=${encodeURIComponent(arg(name, ""))}`).join("");
const url = mode === "generate" ? `bench.html?run=1&${CONFIGS[config]}&tokens=${tokens}&runs=${runs}${passed}` : `bench.html?mode=${mode}${passed}` + (mode === "quality" && process.argv.includes("--tokens") ? "&tokens=" + tokens : "");
const report = await withPage(url, (page) => pageResult<BenchReport>(page, "__bench", 3_600_000), { args: mode === "generate" ? [] : ["--enable-webgpu-developer-features"] });
assertRealGpu(report.gpu);
const powerAfter = powerState();

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const pad = (value: string | number, width: number) => String(value).padStart(width);

console.log(`Adapter: ${describeGpu(report.gpu)}`);
console.log(`Browser: ${report.gpu.userAgent} (${headed ? "headed" : "headless"})`);
console.log(`Power: ${power}${powerAfter === power ? "" : ` at the start, ${powerAfter} at the end`}`);

function printGenerate(r: GenerateBench) {
  console.log(`Engine: matmul=${r.options.matmul} for many rows and ${r.options.matvec} for one row, layernorm and attention ${r.options.others}, logits=${r.options.logits}, KV cache ${r.options.kvCache ? "on" : "off"}, weights ${r.options.precision}`);
  console.log(weightLine(r.weights));
  console.log(`Prompt: ${JSON.stringify(r.prompt)} (${r.promptTokens} tokens), greedy, ${tokens} new tokens, ${runs} run(s), median across runs`);
  console.log(r.matchesReference === null ? "Reference check: no reference found" : `Reference check: first ${r.referenceTokensChecked} tokens ${r.matchesReference ? "match" : "DO NOT MATCH"} PyTorch greedy${r.options.precision === "fp32" ? "" : " with the same " + r.options.precision + " weights"}`);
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
  const kernels = (r.options.matmul === "naive" && r.options.matvec === "naive" ? "" : `-${r.options.matmul}-${r.options.matvec}`) + (r.options.others === "fast" ? "-fast" : "");
  return { file: `${config}${kernels}${precisionSuffix(r.options.precision)}-${tokens}`, summary: { prefillMs: median(prefill), prefillMsPerRun: prefill, decode: rows } };
}

function printPrefill(r: PrefillBench) {
  console.log(`One pass over a prompt, ${r.reps} repetitions each, median ms (prompt tokens/sec). The pass ends when the last position's logits are read back.`);
  console.log(`${pad("prompt tokens", 13)} ${r.configs.map((c) => pad(c.name, 24)).join(" ")}`);
  const rows = r.lengths.map((length, i) => {
    const cells = r.configs.map((c) => ({ name: c.name, ms: median(c.ms[i]), min: Math.min(...c.ms[i]), max: Math.max(...c.ms[i]) }));
    console.log(`${pad(length, 13)} ${cells.map((c) => pad(`${c.ms.toFixed(1)} ms (${(length / (c.ms / 1000)).toFixed(0)}/s)`, 24)).join(" ")}`);
    return { promptTokens: length, cells };
  });
  // Where the GPU time of the longest prompt goes, from one profiled pass per configuration.
  const last = r.lengths.length - 1;
  const profiles = r.configs.filter((c) => c.profiles[last]?.length).map((c) => {
    const total = sum(c.profiles[last].map((p) => p.ns)) / 1e6;
    const names = [...new Set(c.profiles[last].map((p) => kernelGroup(p.name)))];
    return { name: c.name, totalMs: total, groups: names.map((name) => ({ name, ms: sum(c.profiles[last].filter((p) => kernelGroup(p.name) === name).map((p) => p.ns)) / 1e6 })) };
  });
  if (profiles.length) {
    console.log("\nGPU time by kernel for the " + r.lengths[last] + "-token prompt, ms (one profiled pass):");
    console.log("kernel".padEnd(40) + " " + profiles.map((p) => pad(p.name, 20)).join(" "));
    for (const name of profiles[0].groups.map((g) => g.name)) console.log(name.padEnd(40) + " " + profiles.map((p) => pad((p.groups.find((g) => g.name === name)?.ms ?? 0).toFixed(2), 20)).join(" "));
    console.log("sum".padEnd(40) + " " + profiles.map((p) => pad(p.totalMs.toFixed(2), 20)).join(" "));
  }
  return { file: "prefill" + (process.argv.includes("--configs") ? "-" + arg("configs", "").replaceAll(",", "_").replaceAll("+", "-") : "-kernels"), summary: { rows, profiles } };
}

function kernelGroup(name: string): string {
  if (name === "logits") return "output head matmul (768 -> 50257)";
  if (name === "emb") return "embedding";
  if (name.endsWith("ln_1") || name.endsWith("ln_2") || name === "ln_f") return "layernorm";
  if (name.endsWith(".attn.c_attn")) return "QKV projection matmul (768 -> 2304)";
  if (name.endsWith(".attn.kv_append")) return "cache append";
  if (name.endsWith(".attn.scores")) return "attention scores";
  if (name.endsWith(".attn.probs")) return "attention softmax";
  if (name.endsWith(".attn.mix")) return "attention mix over values";
  if (name.endsWith(".attn")) return "attention output matmul (768 -> 768)";
  if (name.endsWith(".mlp.c_fc")) return "MLP matmul 1 (768 -> 3072)";
  if (name.endsWith(".mlp.act")) return "GELU";
  if (name.endsWith(".mlp")) return "MLP matmul 2 (3072 -> 768)";
  return "residual add";
}

function printBreakdown(r: BreakdownBench) {
  console.log(`Engine: KV cache on, logits=last, matmul=${r.options.matmul} for many rows and ${r.options.matvec} for one row, layernorm and attention ${r.options.others}, weights ${r.options.precision}. Greedy from the 8-token prompt. ${r.dispatchesPerStep} dispatches per decode step.`);
  console.log(weightLine(r.weights));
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
  return { file: "breakdown" + (r.options.matvec === "naive" ? "" : "-" + r.options.matvec) + (r.options.others === "fast" ? "-fast" : "") + precisionSuffix(r.options.precision), summary: points };
}

const precisionSuffix = (precision: string) => (precision === "fp32" ? "" : "-" + precision);
const mb = (bytes: number) => (bytes / 1e6).toFixed(1);

function weightLine(w: GenerateBench["weights"]): string {
  return "Weights on the GPU: " + mb(w.model) + " MB at this precision, " + mb(w.perDecodeToken) + " MB read per decode token" + (w.quantizedCopies ? "; the copies are " + mb(w.quantizedCopies) + " MB beside the fp32 weights (" + mb(w.resident) + " MB resident), made in " + (w.quantizeMs / 1000).toFixed(2) + " s" : "");
}

function printQuality(r: QualityBench) {
  console.log("Engine: matmul=" + r.options.matmul + " for many rows and " + r.options.matvec + " for one row, layernorm and attention " + r.options.others + ". Only the weights' precision changes.");
  console.log("Text: " + r.passages.map((p) => p.name + " (" + p.tokens + " tokens)").join(", ") + "; " + r.positions + " predicted positions, each passage one forward pass.");
  const rows = r.precisions.map((p) => ({
    precision: p.precision,
    modelMB: p.weights.model / 1e6,
    perDecodeTokenMB: p.weights.perDecodeToken / 1e6,
    copiesMB: p.weights.quantizedCopies / 1e6,
    residentMB: p.weights.resident / 1e6,
    quantizeSeconds: p.weights.quantizeMs / 1000,
    perplexity: p.perplexity,
    top1VsEngineFp32: p.top1.engineFp32 / r.positions,
    top1VsTorchFp32: p.top1.torchFp32 / r.positions,
    top1VsTorchSameWeights: p.top1.torchSame / r.positions,
    logitError: p.logitError,
    centredLogitError: p.centredLogitError,
    torch: p.torch,
    greedyMatched: p.greedy.map((g) => g.matched),
  }));
  const percent = (fraction: number) => (fraction * 100).toFixed(2) + "%";
  console.log("\nMemory:");
  console.log("precision".padEnd(12) + pad("model MB", 10) + pad("MB read per decode token", 26) + pad("copies beside fp32, MB", 24) + pad("resident MB", 13) + pad("quantize s", 12));
  for (const row of rows) console.log(row.precision.padEnd(12) + pad(row.modelMB.toFixed(1), 10) + pad(row.perDecodeTokenMB.toFixed(1), 26) + pad(row.copiesMB.toFixed(1), 24) + pad(row.residentMB.toFixed(1), 13) + pad(row.quantizeSeconds.toFixed(2), 12));
  console.log("\nQuality over the " + r.positions + " positions (PyTorch with the same weights in brackets):");
  console.log("precision".padEnd(12) + pad("perplexity", 20) + pad("top-1 = fp32 engine", 30) + pad("top-1 = fp32 PyTorch", 22) + pad("top-1 = PyTorch, same weights", 31));
  for (const [i, row] of rows.entries()) {
    const p = r.precisions[i];
    console.log(row.precision.padEnd(12) + pad(row.perplexity.toFixed(4) + " (" + row.torch.perplexity.toFixed(4) + ")", 20) + pad(p.top1.engineFp32 + "/" + r.positions + " " + percent(row.top1VsEngineFp32) + " (" + percent(row.torch.top1AgreementWithFp32) + ")", 30) + pad(percent(row.top1VsTorchFp32), 22) + pad(percent(row.top1VsTorchSameWeights), 31));
  }
  console.log("\nLogit error over every position and vocabulary entry (PyTorch with the same weights against fp32 PyTorch in brackets):");
  console.log("Centred: against the fp32 engine after taking out each position's mean difference, which changes no probability.");
  console.log("precision".padEnd(12) + pad("max, vs fp32 engine", 22) + pad("mean, vs fp32 engine", 22) + pad("max, centred", 14) + pad("mean, centred", 15) + pad("max, vs fp32 PyTorch", 30) + pad("mean, vs fp32 PyTorch", 30));
  for (const row of rows) console.log(row.precision.padEnd(12) + pad(row.logitError.engineFp32.max.toFixed(4), 22) + pad(row.logitError.engineFp32.mean.toFixed(5), 22) + pad(row.centredLogitError.max.toFixed(4), 14) + pad(row.centredLogitError.mean.toFixed(5), 15) + pad(row.logitError.torchFp32.max.toFixed(4) + " (" + row.torch.maxLogitErr.toFixed(4) + ")", 30) + pad(row.logitError.torchFp32.mean.toFixed(5) + " (" + row.torch.meanLogitErr.toFixed(5) + ")", 30));
  console.log("\nGreedy generation with the KV cache, " + r.greedyTokens + " tokens: how many equal the fp32 engine's before the first that differs.");
  console.log("precision".padEnd(12) + r.precisions[0].greedy.map((g) => pad(JSON.stringify(g.prompt.slice(0, 18)), 24)).join(""));
  for (const row of rows) console.log(row.precision.padEnd(12) + row.greedyMatched.map((matched) => pad(matched === r.greedyTokens ? "all " + matched : matched, 24)).join(""));
  return { file: "quality", summary: rows };
}

function printKernels(r: KernelBench) {
  console.log("Each kernel alone on random data. ms is the median GPU time of one dispatch (timestamp queries); wall is per dispatch with all repetitions in one submit.");
  console.log("GMAC/s is billions of multiply-adds per second; GB/s is the weight matrix's bytes divided by the time.");
  const rows = r.cases.map((c) => {
    const ms = c.gpuMs.length ? median(c.gpuMs) : c.wallMs;
    return { kernel: c.kernel, shape: c.shape, rows: c.rows, ms, minMs: c.gpuMs.length ? Math.min(...c.gpuMs) : c.wallMs, wallMs: c.wallMs, coldMs: c.coldGpuMs.length ? median(c.coldGpuMs) : null, gmacPerSec: (c.rows * c.k * c.n) / (ms / 1000) / 1e9, weightGBs: (c.k * c.n * 4) / (ms / 1000) / 1e9, maxError: c.maxError };
  });
  for (const shape of new Set(rows.map((row) => row.shape))) {
    for (const count of new Set(rows.filter((row) => row.shape === shape).map((row) => row.rows))) {
      console.log(`\n${shape}, ${count} row(s)`);
      console.log(`${"kernel".padEnd(18)} ${pad("ms", 9)} ${pad("min ms", 9)} ${pad("wall ms", 9)} ${pad("GMAC/s", 8)} ${pad("GB/s", 8)} ${pad("max err", 9)} ${pad("cold ms", 9)} ${pad("cold GB/s", 9)}`);
      for (const row of rows.filter((x) => x.shape === shape && x.rows === count)) {
        console.log(`${row.kernel.padEnd(18)} ${pad(row.ms.toFixed(3), 9)} ${pad(row.minMs.toFixed(3), 9)} ${pad(row.wallMs.toFixed(3), 9)} ${pad(row.gmacPerSec.toFixed(1), 8)} ${pad(row.weightGBs.toFixed(1), 8)} ${pad(row.maxError.toExponential(1), 9)} ${pad(row.coldMs === null ? "" : row.coldMs.toFixed(3), 9)} ${pad(row.coldMs === null ? "" : (row.weightGBs * row.ms / row.coldMs).toFixed(1), 9)}${row.maxError > 1e-4 ? "  WRONG" : ""}`);
      }
    }
  }
  return { file: "kernels", summary: rows };
}

function printRoofline(r: RooflineBench) {
  console.log("A kernel that only adds up a large buffer: every invocation reads one contiguous run. GB/s is bytes read divided by the median GPU time of a dispatch.");
  console.log(`${pad("buffer MB", 10)} ${pad("run bytes", 10)} ${pad("workgroup", 10)} ${pad("invocations", 12)} ${pad("ms", 9)} ${pad("min ms", 9)} ${pad("wall ms", 9)} ${pad("GB/s", 8)} ${pad("best GB/s", 10)}`);
  const rows = r.points.map((p) => {
    const ms = p.gpuMs.length ? median(p.gpuMs) : p.wallMs;
    const minMs = p.gpuMs.length ? Math.min(...p.gpuMs) : p.wallMs;
    console.log(`${pad(p.bytes / 1048576, 10)} ${pad(p.run * 16, 10)} ${pad(p.group, 10)} ${pad(p.invocations, 12)} ${pad(ms.toFixed(3), 9)} ${pad(minMs.toFixed(3), 9)} ${pad(p.wallMs.toFixed(3), 9)} ${pad((p.bytes / (ms / 1000) / 1e9).toFixed(1), 8)} ${pad((p.bytes / (minMs / 1000) / 1e9).toFixed(1), 10)}${p.correct ? "" : "  WRONG SUM"}`);
    return { bytes: p.bytes, runBytes: p.run * 16, workgroup: p.group, invocations: p.invocations, ms, minMs, wallMs: p.wallMs, gbPerSec: p.bytes / (ms / 1000) / 1e9, correct: p.correct };
  });
  const best = rows.filter((row) => row.correct).reduce((a, b) => (b.gbPerSec > a.gbPerSec ? b : a));
  console.log(`\nPeak: ${best.gbPerSec.toFixed(1)} GB/s (${best.bytes / 1048576} MB buffer, runs of ${best.runBytes} bytes, workgroups of ${best.workgroup})`);
  return { file: "roofline", summary: { peakGBs: best.gbPerSec, rows } };
}

const printed = report.mode === "generate" ? printGenerate(report) : report.mode === "prefill" ? printPrefill(report) : report.mode === "breakdown" ? printBreakdown(report) : report.mode === "quality" ? printQuality(report) : report.mode === "kernels" ? printKernels(report) : printRoofline(report);
const dir = join(root, "bench-results");
mkdirSync(dir, { recursive: true });
const file = join(dir, `${printed.file}-${headed ? "headed" : "headless"}.json`);
writeFileSync(file, JSON.stringify({ when: new Date().toISOString(), headed, power, powerAfter, summary: printed.summary, ...report }, null, 1));
console.log(`\nWrote ${file}`);
if (report.mode === "generate" && report.matchesReference === false) process.exit(1);
