import { assembleRows, comparePrompt, tolerance, TOLERANCE_RULE, type PromptResult } from "../compare/compare.ts";
import { loadManifest, loadReferenceTensors, tensorF32 } from "../compare/reference.ts";
import { BASELINE_OPTIONS, Engine, type EngineOptions, type TracedTensor } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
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
  /**
   * The KV-cache path against the same reference: the whole prompt in one prefill, and a
   * short prefill followed by one-token decode steps whose rows are stitched together.
   */
  cached: { label: string; result: PromptResult }[];
  greedyCached: GreedyResult;
  /**
   * Every matmul kernel other than the naive one, selected for both many rows and one row,
   * then the fast layernorm and attention kernels, alone and with the fastest
   * matmul kernels. Each: the full pass, a cached prefill of the whole prompt, and a short
   * prefill followed by one-token decode steps, on both prompts, and greedy generation with
   * the cache.
   */
  kernels: { name: string; passes: { label: string; result: PromptResult }[]; greedy: GreedyResult }[];
  /** Sampling with a fixed seed, cache off against cache on. */
  sampled: { tokens: number; temperature: number; topK: number; seed: number; matched: number; text: string };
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

  // An odd, short prefill, then every remaining token as its own decode step, with each
  // step's row stitched into place.
  const cachedSteps = async (prompt: (typeof manifest.prompts)[number]) => {
    const ids = prompt.token_ids;
    const prefillLength = prompt.name === "short" ? 3 : 5;
    say("KV cache (matmul " + engine.options.matmul + " / " + engine.options.matvec + ", others " + engine.options.others + '), "' + prompt.name + '": prefill of ' + prefillLength + ", then " + (ids.length - prefillLength) + " decode steps…");
    engine.reset();
    const steps: { start: number; trace: Map<string, TracedTensor> }[] = [{ start: 0, trace: (await engine.extend(ids.slice(0, prefillLength), { trace: true })).trace! }];
    for (let t = prefillLength; t < ids.length; t++) steps.push({ start: t, trace: (await engine.extend([ids[t]], { trace: true })).trace! });
    return {
      label: prompt.name + ": prefill of " + prefillLength + ", then " + (ids.length - prefillLength) + " one-token decode steps",
      result: comparePrompt(prompt, await loadReferenceTensors(prompt), assembleRows(prompt.tensors, steps)),
    };
  };

  // The KV-cache path, with logits for every row so each one is compared.
  await engine.setOptions({ ...BASELINE_OPTIONS, kvCache: true });
  const cached: CompareReport["cached"] = [];
  for (const prompt of manifest.prompts) {
    const ids = prompt.token_ids;
    const reference = await loadReferenceTensors(prompt);
    say(`KV cache, "${prompt.name}": prefill of ${ids.length} tokens…`);
    engine.reset();
    const prefill = await engine.extend(ids, { trace: true });
    cached.push({ label: `${prompt.name}: prefill of all ${ids.length} tokens`, result: comparePrompt(prompt, reference, prefill.trace!) });

    cached.push(await cachedSteps(prompt));
  }

  say("Greedy generation against PyTorch…");
  const g = manifest.greedy;
  const promptIds = manifest.prompts.find((p) => p.name === g.prompt)!.token_ids;
  const greedyRun = async (options: EngineOptions): Promise<GreedyResult> => {
    await engine.setOptions(options);
    const got: number[] = [];
    for await (const token of generate(engine, promptIds, { maxNewTokens: g.new_token_ids.length, temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false })) {
      got.push(token.id);
    }
    const step = got.findIndex((id, i) => id !== g.new_token_ids[i]);
    return {
      tokens: g.new_token_ids.length,
      matched: step === -1 ? got.length : step,
      divergence: step === -1 ? null : { step, expected: g.new_token_ids[step], got: got[step], referenceMargin: g.top1_minus_top2[step] },
      smallestReferenceMargin: Math.min(...g.top1_minus_top2),
      text: decode(got),
    };
  };
  const greedy = await greedyRun(BASELINE_OPTIONS);
  const greedyCached = await greedyRun({ ...BASELINE_OPTIONS, logits: "last", kvCache: true });

  const variants: { name: string; options: EngineOptions }[] = [
    ...(Object.keys(MATMUL_KERNELS) as MatmulName[]).filter((kernel) => kernel !== "naive").map((name) => ({ name, options: { ...BASELINE_OPTIONS, matmul: name, matvec: name } })),
    { name: "fast", options: { ...BASELINE_OPTIONS, others: "fast" } },
    { name: "blocked/split+fast", options: { ...BASELINE_OPTIONS, matmul: "blocked", matvec: "split", others: "fast" } },
  ];
  const kernels: CompareReport["kernels"] = [];
  for (const { name, options } of variants) {
    await engine.setOptions(options);
    const passes: CompareReport["kernels"][number]["passes"] = [];
    for (const prompt of manifest.prompts) {
      const reference = await loadReferenceTensors(prompt);
      say("Kernels " + name + ', "' + prompt.name + '": full forward pass…');
      const { trace } = await engine.forward(prompt.token_ids, { trace: true });
      passes.push({ label: prompt.name + ": full forward pass", result: comparePrompt(prompt, reference, trace!) });
      say("Kernels " + name + ', "' + prompt.name + '": prefill of the whole prompt with the KV cache…');
      engine.reset();
      const prefill = await engine.extend(prompt.token_ids, { trace: true });
      passes.push({ label: prompt.name + ": prefill of all " + prompt.token_ids.length + " tokens with the cache", result: comparePrompt(prompt, reference, prefill.trace!) });
      passes.push(await cachedSteps(prompt));
    }
    say("Kernels " + name + ": greedy generation with the KV cache…");
    kernels.push({ name, passes, greedy: await greedyRun({ ...options, logits: "last", kvCache: true }) });
  }

  say("Sampling with a fixed seed, cache off against cache on…");
  const sampling = { maxNewTokens: 64, temperature: 0.8, topK: 40, seed: 1, stopAtEndOfText: false };
  const sampledRun = async (kvCache: boolean) => {
    await engine.setOptions({ ...BASELINE_OPTIONS, logits: "last", kvCache });
    const got: number[] = [];
    for await (const token of generate(engine, promptIds, sampling)) got.push(token.id);
    return got;
  };
  const sampledOff = await sampledRun(false);
  const sampledOn = await sampledRun(true);
  const firstDifference = sampledOn.findIndex((id, i) => id !== sampledOff[i]);
  const sampled = { tokens: sampling.maxNewTokens, temperature: sampling.temperature, topK: sampling.topK, seed: sampling.seed, matched: firstDifference === -1 ? sampledOn.length : firstDifference, text: decode(sampledOn) };

  return {
    gpu,
    reference: { torch: manifest.torch, transformers: manifest.transformers, device: manifest.device, dtype: manifest.dtype },
    toleranceRule: TOLERANCE_RULE,
    injected,
    tokenizer,
    prompts,
    lastPositionOnly,
    greedy,
    cached,
    greedyCached,
    kernels,
    sampled,
    uncapturedErrors,
    pass:
      !gpu.adapter.isFallbackAdapter &&
      tokenizer.every((t) => t.match) &&
      prompts.every((p) => p.pass) &&
      lastPositionOnly.every((p) => p.pass) &&
      greedy.divergence === null &&
      cached.every((c) => c.result.pass) &&
      greedyCached.divergence === null &&
      kernels.every((kernel) => kernel.passes.every((p) => p.result.pass) && kernel.greedy.divergence === null) &&
      sampled.matched === sampled.tokens &&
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
  html += `<p>KV cache, greedy: ${report.greedyCached.matched} of ${report.greedyCached.tokens} tokens match PyTorch ${mark(report.greedyCached.divergence === null)}.
    KV cache, sampling (temperature ${report.sampled.temperature}, top-k ${report.sampled.topK}, seed ${report.sampled.seed}): ${report.sampled.matched} of ${report.sampled.tokens} tokens identical with the cache off and on ${mark(report.sampled.matched === report.sampled.tokens)}.</p>`;
  html += "<h2>Other kernels: " + mark(report.kernels.every((k) => k.passes.every((p) => p.result.pass) && k.greedy.divergence === null)) + "</h2>";
  html += "<p>Each matmul kernel is selected for both many rows and one row. <em>fast</em> is the fast layernorm and attention kernels with the naive matmul, and <em>blocked/split+fast</em> is everything on. All are compared with the same reference and the same tolerance.</p>";
  html += "<table><tr><th>kernel</th><th>pass</th><th>tensors within tolerance</th><th>worst tensor</th><th>% of its tolerance</th><th>top-1, top-5</th><th>argmax</th><th></th></tr>";
  for (const kernel of report.kernels) {
    for (const { label, result: p } of kernel.passes) {
      html += "<tr><td>" + kernel.name + "</td><td>" + escapeHtml(label) + "</td><td>" + p.rows.filter((r) => r.pass).length + "/" + p.rows.length + "</td><td>" + p.worst.name + "</td><td>" + (p.worst.ratioToTolerance * 100).toFixed(1) + "</td><td>" + mark(p.top1.match && p.top5.match) + "</td><td>" + p.argmaxMatches + "/" + p.tokens + "</td><td>" + mark(p.pass) + "</td></tr>";
    }
    html += "<tr><td>" + kernel.name + "</td><td>greedy with the KV cache</td><td colspan=5>" + kernel.greedy.matched + " of " + kernel.greedy.tokens + " tokens match PyTorch</td><td>" + mark(kernel.greedy.divergence === null) + "</td></tr>";
  }
  html += "</table>";
  if (report.uncapturedErrors.length) html += `<p class="error">${escapeHtml(report.uncapturedErrors.join("\n"))}</p>`;
  const sections = [...report.prompts.map((p) => ({ title: `Full forward pass, prompt "${p.name}", ${p.tokens} tokens`, p })), ...report.cached.map((c) => ({ title: `KV cache, ${c.label}`, p: c.result }))];
  for (const { title, p } of sections) {
    html += `<h2>${title}: ${mark(p.pass)}</h2>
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
