import { comparePrompt, tolerance, TOLERANCE_RULE, type PromptResult } from "../compare/compare.ts";
import { loadManifest, loadReferenceTensors, tensorF32 } from "../compare/reference.ts";
import { BASELINE_OPTIONS, Engine } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { requestGpu, type GpuReport } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { decode, encode } from "../tokenizer.ts";
import { escapeHtml, gpuPanel } from "./gpu-panel.ts";

export interface GreedyResult {
  tokens: number;
  matched: number;
  /** The first step where the engine and PyTorch picked different tokens, if any. */
  divergence: null | { step: number; expected: number; got: number; referenceMargin: number };
  smallestReferenceMargin: number;
  text: string;
}

export interface CompareReport {
  gpu: GpuReport;
  reference: { torch: string; transformers: string; device: string; dtype: string };
  toleranceRule: string;
  /** A deliberately injected bug, used to show the harness catches one. */
  injected: string | null;
  tokenizer: { name: string; match: boolean }[];
  prompts: PromptResult[];
  /** The `logits: "last"` option: its one row of logits against the reference's last row. */
  lastPositionOnly: { name: string; maxAbsErr: number; tolerance: number; pass: boolean }[];
  greedy: GreedyResult;
  uncapturedErrors: string[];
  pass: boolean;
}

declare global {
  interface Window {
    __compare?: CompareReport;
    __error?: string;
  }
}

const status = document.querySelector<HTMLParagraphElement>("#status")!;
const out = document.querySelector<HTMLDivElement>("#out")!;
const say = (text: string) => {
  status.textContent = text;
  console.log(text);
};
const sci = (v: number) => (Number.isFinite(v) ? v.toExponential(2) : String(v));

async function run(): Promise<CompareReport> {
  const { device, report: gpu } = await requestGpu();
  out.insertAdjacentHTML("beforeend", gpuPanel(gpu));
  const uncapturedErrors: string[] = [];
  device.addEventListener("uncapturederror", (event) => uncapturedErrors.push(event.error.message));

  say("Loading reference manifest and weights…");
  const manifest = await loadManifest();
  const weights = await loadModel(device);
  // ?inject=eps runs with the wrong layernorm epsilon, to show that the comparison flags a
  // subtle bug at the first tensor it touches.
  const inject = new URLSearchParams(location.search).get("inject");
  let injected: string | null = null;
  if (inject === "eps") {
    weights.config.layerNormEps = 1e-6;
    injected = "layernorm epsilon 1e-6 instead of 1e-5";
  } else if (inject) {
    throw new Error(`Unknown ?inject=${inject}`);
  }
  const engine = await Engine.create(device, weights, BASELINE_OPTIONS);

  const tokenizer = manifest.prompts.map((p) => ({ name: p.name, match: JSON.stringify(encode(p.text)) === JSON.stringify(p.token_ids) }));

  const prompts: PromptResult[] = [];
  const lastRows: { name: string; ids: number[]; expected: Float32Array; tolerance: number }[] = [];
  for (const prompt of manifest.prompts) {
    say(`Comparing "${prompt.name}" (${prompt.token_ids.length} tokens)…`);
    const reference = await loadReferenceTensors(prompt);
    const { trace } = await engine.forward(encode(prompt.text), { trace: true });
    prompts.push(comparePrompt(prompt, reference, trace!));
    const logits = prompt.tensors.find((t) => t.name === "logits")!;
    const vocab = logits.shape[1];
    lastRows.push({ name: prompt.name, ids: prompt.token_ids, expected: tensorF32(reference, "logits").slice((logits.shape[0] - 1) * vocab), tolerance: tolerance(logits) });
  }

  // The same forward pass with logits computed for the last position only.
  await engine.setOptions({ ...BASELINE_OPTIONS, logits: "last" });
  const lastPositionOnly: CompareReport["lastPositionOnly"] = [];
  for (const row of lastRows) {
    const { logits } = await engine.forward(row.ids);
    let maxAbsErr = 0;
    for (let i = 0; i < logits.length; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(logits[i] - row.expected[i]));
    lastPositionOnly.push({ name: row.name, maxAbsErr, tolerance: row.tolerance, pass: maxAbsErr <= row.tolerance });
  }
  await engine.setOptions(BASELINE_OPTIONS);

  say("Greedy generation against PyTorch…");
  const g = manifest.greedy;
  const promptIds = manifest.prompts.find((p) => p.name === g.prompt)!.token_ids;
  const got: number[] = [];
  for await (const token of generate(engine, promptIds, { maxNewTokens: g.new_token_ids.length, temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false })) {
    got.push(token.id);
  }
  const step = got.findIndex((id, i) => id !== g.new_token_ids[i]);
  const greedy: GreedyResult = {
    tokens: g.new_token_ids.length,
    matched: step === -1 ? got.length : step,
    divergence: step === -1 ? null : { step, expected: g.new_token_ids[step], got: got[step], referenceMargin: g.top1_minus_top2[step] },
    smallestReferenceMargin: Math.min(...g.top1_minus_top2),
    text: decode(got),
  };

  return {
    gpu,
    reference: { torch: manifest.torch, transformers: manifest.transformers, device: manifest.device, dtype: manifest.dtype },
    toleranceRule: TOLERANCE_RULE,
    injected,
    tokenizer,
    prompts,
    lastPositionOnly,
    greedy,
    uncapturedErrors,
    pass:
      !gpu.adapter.isFallbackAdapter &&
      tokenizer.every((t) => t.match) &&
      prompts.every((p) => p.pass) &&
      lastPositionOnly.every((p) => p.pass) &&
      greedy.divergence === null &&
      uncapturedErrors.length === 0,
  };
}

function render(report: CompareReport) {
  const mark = (ok: boolean) => (ok ? '<span class="ok">pass</span>' : '<span class="bad">FAIL</span>');
  let html = `<h2>Result: ${mark(report.pass)}</h2>
    <p>Reference: PyTorch ${report.reference.torch}, transformers ${report.reference.transformers}, ${report.reference.device} ${report.reference.dtype}.
    A tensor passes when ${report.toleranceRule}.</p>${report.injected ? `<p class="bad">Injected bug: ${escapeHtml(report.injected)}. This run is expected to fail.</p>` : ""}
    <p>Tokenizer matches Python: ${report.tokenizer.map((t) => `${t.name} ${mark(t.match)}`).join(", ")}</p>
    <p>Last-position-only logits: ${report.lastPositionOnly.map((p) => `${p.name} ${mark(p.pass)} (max abs err ${sci(p.maxAbsErr)})`).join(", ")}</p>
    <p>Greedy: ${report.greedy.matched} of ${report.greedy.tokens} tokens match PyTorch ${mark(report.greedy.divergence === null)}
    <span class="muted">(smallest top-1/top-2 logit gap in the reference: ${report.greedy.smallestReferenceMargin.toFixed(4)})</span></p>`;
  if (report.uncapturedErrors.length) html += `<p class="error">${escapeHtml(report.uncapturedErrors.join("\n"))}</p>`;
  for (const p of report.prompts) {
    html += `<h2>Prompt "${p.name}", ${p.tokens} tokens: ${mark(p.pass)}</h2>
      <p>Final top-1 ${mark(p.top1.match)}, top-5 ${mark(p.top5.match)} (max logit error among them ${sci(p.top5.maxLogitErr)}),
      argmax matches at ${p.argmaxMatches}/${p.tokens} positions.
      ${p.firstFailure ? `First diverging tensor: <strong class="bad">${p.firstFailure}</strong>.` : `Worst tensor: ${p.worst.name} at ${(p.worst.ratioToTolerance * 100).toFixed(1)}% of tolerance.`}</p>
      <table><tr><th>tensor</th><th>shape</th><th>max abs err</th><th>mean abs err</th><th>max |ref|</th><th>tolerance</th><th>fp32 vs fp64 PyTorch</th><th></th></tr>`;
    for (const r of p.rows) {
      html += `<tr><td>${r.name}</td><td>${r.shape.join("×")}</td><td>${sci(r.maxAbsErr)}</td><td>${sci(r.meanAbsErr)}</td><td>${r.refMaxAbs.toPrecision(4)}</td><td>${sci(r.tolerance)}</td><td>${sci(r.fp64MaxAbsErr)}</td><td>${mark(r.pass)} ${escapeHtml(r.note ?? "")}</td></tr>`;
    }
    html += "</table>";
  }
  out.insertAdjacentHTML("beforeend", html);
}

run().then(
  (report) => {
    render(report);
    say(report.pass ? "Done: everything matches." : "Done: mismatches found.");
    window.__compare = report;
  },
  (error: unknown) => {
    const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
    status.outerHTML = `<p class="error">${escapeHtml(message)}</p>`;
    console.error(message);
    window.__error = message;
  },
);
