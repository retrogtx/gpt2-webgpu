// Baseline tokens/sec in real Chrome on this machine's GPU.
//   pnpm bench                       256 tokens, 3 runs, logits for every position (the baseline)
//   pnpm bench --tokens 512 --runs 1
//   pnpm bench --logits last         logits for the last position only
//   pnpm bench --headed              visible Chrome window
//
// Time is wall-clock (performance.now) around each token: from starting the forward pass
// to holding the sampled id after the logits were read back from the GPU, so a token is
// only counted once its GPU work has finished.
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { BenchReport } from "../src/pages/bench.ts";
import { assertRealGpu, describeGpu, headed, pageResult, root, withPage } from "./chrome.ts";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf(`--${name}`);
  return at === -1 ? fallback : process.argv[at + 1];
};
const tokens = Number(arg("tokens", "256"));
const runs = Number(arg("runs", "3"));
const logits = arg("logits", "all");

const report = await withPage(`bench.html?tokens=${tokens}&runs=${runs}&logits=${logits}`, (page) => pageResult<BenchReport>(page, "__bench", 3_600_000));
assertRealGpu(report.gpu);

// macOS power state changes GPU speed a lot (Low Power Mode is the default on battery on
// some setups), so it is recorded with every result.
function powerState(): string {
  if (process.platform !== "darwin") return "unknown (not macOS)";
  try {
    const source = /'(.+?)'/.exec(execFileSync("pmset", ["-g", "batt"], { encoding: "utf8" }))?.[1] ?? "unknown source";
    const mode = /^\s*powermode\s+(\d)/m.exec(execFileSync("pmset", ["-g"], { encoding: "utf8" }))?.[1];
    return `${source}, ${mode === "1" ? "Low Power Mode ON" : mode === "2" ? "High Power Mode" : "Low Power Mode off"}`;
  } catch {
    return "unknown";
  }
}
const power = powerState();

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const checkpoints = [16, 32, 64, 128, 256, 512, 768, 1000].filter((n) => n <= tokens);

console.log(`Adapter: ${describeGpu(report.gpu)}`);
console.log(`Browser: ${report.gpu.userAgent} (${headed ? "headed" : "headless"})`);
console.log(`Power: ${power}`);
console.log(`Engine: matmul=${report.options.matmul}, logits=${report.options.logits}, fp32, no KV cache`);
console.log(`Prompt: ${JSON.stringify(report.prompt)} (${report.promptTokens} tokens), greedy, ${tokens} new tokens, ${runs} run(s), median across runs`);
console.log(report.matchesReference === null ? "Reference check: no reference found" : `Reference check: first ${report.referenceTokensChecked} tokens ${report.matchesReference ? "match" : "DO NOT MATCH"} PyTorch greedy`);
console.log(`\n${"new tokens".padStart(10)} ${"final seq len".padStart(13)} ${"total s".padStart(8)} ${"tokens/sec".padStart(10)} ${"range across runs".padStart(18)} ${"ms/token at that length".padStart(24)}`);
const rows = checkpoints.map((n) => {
  const perRun = report.runs.map((ms) => sum(ms.slice(0, n)) / 1000);
  const totalSeconds = median(perRun);
  const range = `${(n / Math.max(...perRun)).toFixed(2)}-${(n / Math.min(...perRun)).toFixed(2)}`;
  // Cost of one token at this sequence length: the median over the last 8 tokens before the checkpoint.
  const msAtLength = median(report.runs.map((ms) => median(ms.slice(n - 8, n))));
  console.log(`${String(n).padStart(10)} ${String(report.promptTokens + n).padStart(13)} ${totalSeconds.toFixed(2).padStart(8)} ${(n / totalSeconds).toFixed(2).padStart(10)} ${range.padStart(18)} ${msAtLength.toFixed(1).padStart(24)}`);
  return { newTokens: n, finalSeqLen: report.promptTokens + n, totalSeconds, tokensPerSec: n / totalSeconds, tokensPerSecPerRun: perRun.map((s) => n / s), msPerTokenAtLength: msAtLength };
});

const dir = join(root, "bench-results");
mkdirSync(dir, { recursive: true });
const file = join(dir, `baseline-${logits}-${tokens}-${headed ? "headed" : "headless"}.json`);
writeFileSync(file, JSON.stringify({ when: new Date().toISOString(), headed, power, summary: rows, ...report }, null, 1));
console.log(`\nWrote ${file}`);
if (report.matchesReference === false) process.exit(1);
