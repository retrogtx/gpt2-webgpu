// One command: run the engine in real Chrome on this machine's GPU and compare every
// saved tensor with the PyTorch reference. Exits non-zero on any mismatch.
//   pnpm compare            headless Chrome
//   pnpm compare --headed   visible Chrome window
//   pnpm compare --all      print every tensor instead of a per-block summary
//   pnpm compare --json f   also write the full report to file f
//   pnpm compare --screenshot f.png   also save a full-page screenshot of the comparison page
//   pnpm compare --inject eps   run with a wrong layernorm epsilon; succeeds only if the comparison catches it
import { writeFileSync } from "node:fs";
import type { CompareReport } from "../src/pages/compare.ts";
import { assertRealGpu, describeGpu, pageResult, withPage } from "./chrome.ts";

const showAll = process.argv.includes("--all");
const screenshotAt = process.argv.indexOf("--screenshot");
const injectAt = process.argv.indexOf("--inject");
const inject = injectAt === -1 ? null : process.argv[injectAt + 1];
const report = await withPage(`compare.html${inject ? `?inject=${inject}` : ""}`, async (page) => {
  const result = await pageResult<CompareReport>(page, "__compare", 600_000);
  if (screenshotAt !== -1) await page.screenshot({ path: process.argv[screenshotAt + 1], fullPage: true });
  return result;
});
const jsonAt = process.argv.indexOf("--json");
if (jsonAt !== -1) writeFileSync(process.argv[jsonAt + 1], JSON.stringify(report, null, 1));
const sci = (v: number) => (Number.isFinite(v) ? v.toExponential(2) : String(v)).padStart(9);

console.log(`Adapter: ${describeGpu(report.gpu)}`);
console.log(`Browser: ${report.gpu.userAgent}`);
assertRealGpu(report.gpu);
console.log(`Reference: PyTorch ${report.reference.torch}, transformers ${report.reference.transformers}, ${report.reference.device} ${report.reference.dtype}`);
console.log(`Tolerance per tensor: ${report.toleranceRule}`);
if (report.injected) console.log(`INJECTED BUG: ${report.injected} (this run must fail)`);
console.log(`Tokenizer vs Python: ${report.tokenizer.map((t) => `${t.name} ${t.match ? "match" : "MISMATCH"}`).join(", ")}`);

const sections = [...report.prompts.map((p) => ({ title: `Full forward pass, prompt "${p.name}" (${p.tokens} tokens)`, p })), ...report.cached.map((c) => ({ title: `KV cache, ${c.label}`, p: c.result }))];
for (const { title, p } of sections) {
  console.log(`\n${title}: ${p.pass ? "PASS" : "FAIL"}`);
  console.log(`  ${"tensor".padEnd(18)} ${"max abs err".padStart(11)} ${"mean abs err".padStart(12)} ${"max |ref|".padStart(10)} ${"tolerance".padStart(10)} ${"fp32-fp64".padStart(10)}`);
  let failuresShown = 0;
  for (const r of p.rows) {
    // Without --all: embeddings, each block's output, the final tensors, and the first few failures.
    const isSummaryRow = !r.name.startsWith("h.") || /^h\.\d+$/.test(r.name) || (!r.pass && failuresShown++ < 5);
    if (!showAll && !isSummaryRow) continue;
    console.log(`  ${r.name.padEnd(18)} ${sci(r.maxAbsErr).padStart(11)} ${sci(r.meanAbsErr).padStart(12)} ${r.refMaxAbs.toPrecision(4).padStart(10)} ${sci(r.tolerance).padStart(10)} ${sci(r.fp64MaxAbsErr).padStart(10)}  ${r.pass ? "ok" : "FAIL"} ${r.note ?? ""}`);
  }
  console.log(`  ${p.rows.filter((r) => r.pass).length}/${p.rows.length} tensors within tolerance; worst is ${p.worst.name} at ${(p.worst.ratioToTolerance * 100).toFixed(1)}% of its tolerance`);
  if (p.firstFailure) console.log(`  FIRST DIVERGING TENSOR: ${p.firstFailure}`);
  console.log(`  final logits top-1: ${p.top1.match ? "match" : `MISMATCH (expected ${p.top1.expected}, got ${p.top1.got})`}; top-5: ${p.top5.match ? "match" : `MISMATCH (expected ${p.top5.expected}, got ${p.top5.got})`}; max logit err in top-5 ${sci(p.top5.maxLogitErr).trim()}`);
  console.log(`  argmax matches PyTorch at ${p.argmaxMatches}/${p.tokens} positions`);
}

console.log(`\nOption logits=last, last row against the reference: ${report.lastPositionOnly.map((p) => `${p.name} max abs err ${sci(p.maxAbsErr).trim()} (tolerance ${sci(p.tolerance).trim()}) ${p.pass ? "ok" : "FAIL"}`).join("; ")}`);
const g = report.greedy;
console.log(`\nGreedy generation: ${g.matched}/${g.tokens} tokens match PyTorch (smallest reference top-1/top-2 gap ${g.smallestReferenceMargin.toFixed(4)})`);
if (g.divergence) console.log(`  DIVERGED at step ${g.divergence.step}: expected ${g.divergence.expected}, got ${g.divergence.got}; reference gap there ${g.divergence.referenceMargin.toFixed(5)}`);
console.log(`  ${JSON.stringify(g.text)}`);
const gc = report.greedyCached;
console.log(`\nKV cache, greedy: ${gc.matched}/${gc.tokens} tokens match PyTorch`);
if (gc.divergence) console.log(`  DIVERGED at step ${gc.divergence.step}: expected ${gc.divergence.expected}, got ${gc.divergence.got}; reference gap there ${gc.divergence.referenceMargin.toFixed(5)}`);
console.log("\nOther kernels, same reference and tolerance. A matmul kernel's name means it is selected for both many rows and one row;");
console.log("fast is the fast layernorm and attention kernels with the naive matmul; blocked/split+fast is everything on:");
console.log("  " + "kernels".padEnd(22) + " " + "pass".padEnd(52) + " " + "tensors".padStart(8) + " " + "worst tensor".padEnd(16) + " " + "% of tol".padStart(8) + "  top-1/5  argmax");
for (const kernel of report.kernels) {
  for (const { label, result: p } of kernel.passes) {
    console.log("  " + kernel.name.padEnd(22) + " " + label.padEnd(52) + " " + (p.rows.filter((r) => r.pass).length + "/" + p.rows.length).padStart(8) + " " + p.worst.name.padEnd(16) + " " + (p.worst.ratioToTolerance * 100).toFixed(1).padStart(8) + "  " + (p.top1.match && p.top5.match ? "match" : "MISMATCH").padEnd(8) + " " + p.argmaxMatches + "/" + p.tokens + "  " + (p.pass ? "PASS" : "FAIL" + (p.firstFailure ? " first at " + p.firstFailure : "")));
  }
  console.log("  " + kernel.name.padEnd(22) + " greedy with the KV cache: " + kernel.greedy.matched + "/" + kernel.greedy.tokens + " tokens match PyTorch" + (kernel.greedy.divergence ? "  DIVERGED at step " + kernel.greedy.divergence.step : ""));
}
console.log("\nQuantized weights, blocked/split+fast, each against PyTorch running the same quantized weights,");
console.log("same rule, with each tensor's rounding scale the larger of the gaps measured with the quantized and with the fp32 weights:");
for (const q of report.quantized) {
  const identical = q.digests.total > 0 && q.digests.matched === q.digests.total;
  console.log("  " + q.precision.padEnd(22) + " " + "weights on the GPU identical to PyTorch's (SHA-256)".padEnd(52) + " " + (q.digests.matched + "/" + q.digests.total).padStart(8) + " tensors, quantized in " + (q.quantizeMs / 1000).toFixed(1) + " s  " + (identical ? "PASS" : "FAIL" + (q.digests.firstMismatch ? " first at " + q.digests.firstMismatch : "")));
  for (const { label, result: p } of q.passes) {
    console.log("  " + q.precision.padEnd(22) + " " + label.padEnd(52) + " " + (p.rows.filter((r) => r.pass).length + "/" + p.rows.length).padStart(8) + " " + p.worst.name.padEnd(16) + " " + (p.worst.ratioToTolerance * 100).toFixed(1).padStart(8) + "  " + (p.top1.match && p.top5.match ? "match" : "MISMATCH").padEnd(8) + " " + p.argmaxMatches + "/" + p.tokens + "  " + (p.pass ? "PASS" : "FAIL" + (p.firstFailure ? " first at " + p.firstFailure : "")));
  }
  console.log("  " + q.precision.padEnd(22) + " greedy with the KV cache: " + q.greedy.matched + "/" + q.greedy.tokens + " tokens match PyTorch" + (q.greedy.divergence ? "  DIVERGED at step " + q.greedy.divergence.step : ""));
}
const sw = report.switching;
console.log("\nSettings switched during greedy generation at fp32 (" + sw.switches.map((x) => x.at + ": " + x.to).join("; ") + "):");
console.log("  " + sw.matchedTorch + "/" + sw.tokens + " tokens match PyTorch, " + sw.matchedPlain + "/" + sw.tokens + " match the plain greedy run");
console.log("Weight precision switched during greedy generation, each stretch against a fresh run at that precision from the text before it:");
console.log("  " + report.precisionSwitching.map((x) => x.precision + " from token " + x.at + ": " + x.matched + "/" + x.tokens).join("; "));
console.log("Passes handed to the GPU a few kernels at a time against the same passes handed over whole, bit for bit:");
for (const x of report.stepwise) console.log("  " + x.settings.padEnd(42) + " " + x.rows + " rows, " + x.kernelsPerSubmit + " kernels at a time: " + (x.different === 0 ? "identical (" + x.values + " logits)" : x.different + " of " + x.values + " logits DIFFER"));
const sp = report.speculative;
console.log("\nSpeculative decoding: " + (sp.pass ? "PASS" : "FAIL"));
console.log("  Rows of one pass against the same rows in passes of their own, bit for bit:");
for (const r of sp.rows) console.log("    " + r.settings.padEnd(58) + " " + String(r.rows).padStart(2) + " rows after " + String(r.cached).padStart(3) + " cached: " + (r.different === 0 ? "identical (" + r.values + " logits)" : r.different + " of " + r.values + " logits DIFFER, by at most " + r.maxAbsDiff.toExponential(2)));
console.log("  Greedy, drafting off and on, against PyTorch:");
for (const g of sp.greedy) console.log("    " + (g.prompt + ", " + g.settings).padEnd(68) + " off " + g.matchedTorchOff + "/" + g.tokens + ", on " + g.matchedTorchOn + "/" + g.tokens + ", on = off " + g.matchedOnOff + "/" + g.tokens + "; " + g.accepted + " of " + g.drafted + " drafts accepted in " + g.passes + " passes, " + g.rejections + " rejections, " + g.tokensAfterFirstRejection + " tokens after the first");
console.log("  Sampling (temperature " + sp.sampling.temperature + ", top-k " + sp.sampling.topK + ", seed " + sp.sampling.seed + "), drafting off against on:");
for (const x of sp.sampled) console.log("    " + (x.prompt + ", " + x.settings).padEnd(68) + " " + x.matched + "/" + x.tokens + " tokens identical; " + x.accepted + " of " + x.drafted + " drafts accepted, " + x.rejections + " rejections");
console.log("  Past the end of the context (" + sp.sliding.prompt + ", " + sp.sliding.tokens + " tokens, the context slid to " + sp.sliding.slideTo + " tokens " + sp.sliding.slides + " times): " + sp.sliding.matched + "/" + sp.sliding.tokens + " tokens identical with drafting off and on; " + sp.sliding.accepted + " of " + sp.sliding.drafted + " drafts accepted");
const s = report.sampled;
console.log(`KV cache, sampling (temperature ${s.temperature}, top-k ${s.topK}, seed ${s.seed}): ${s.matched}/${s.tokens} tokens identical with the cache off and on`);
console.log(`  ${JSON.stringify(s.text)}`);
for (const error of report.uncapturedErrors) console.log(`GPU validation error: ${error}`);

console.log(`\n${report.pass ? "PASS" : "FAIL"}`);
if (report.injected) {
  console.log(report.pass ? "The injected bug was NOT detected." : "The injected bug was detected, as it should be.");
  process.exit(report.pass ? 1 : 0);
}
process.exit(report.pass ? 0 : 1);
