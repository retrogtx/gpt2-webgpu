import { assembleRows, comparePrompt, tolerance, TOLERANCE_RULE, withFp32RoundingScale, type PromptResult } from "../compare/compare.ts";
import { loadManifest, loadReferenceTensors, tensorF32, type Manifest } from "../compare/reference.ts";
import { speculativeChecks, type SpeculativeReport } from "../compare/speculative.ts";
import { BASELINE_OPTIONS, DEMO_KERNELS_PER_SUBMIT, Engine, type EngineOptions, type TracedTensor } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
import { requestGpu, type GpuReport } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { PRECISIONS, type Precision } from "../model/quantize.ts";
import { decode, encode } from "../tokenizer.ts";
import { escapeHtml, gpuPanel } from "./gpu-panel.ts";

export interface GreedyResult {
  ids: number[];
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
  /**
   * Every quantized precision, with the blocked and split matmuls and the fast kernels,
   * against PyTorch running the same quantized weights (reference/<precision>/): first that
   * the weights on the GPU are byte for byte the ones PyTorch used, then the same passes
   * and tolerance as above. Quantization error is in neither side, so a kernel bug is not
   * hidden inside it.
   */
  quantized: {
    precision: Precision;
    /** Milliseconds to read the fp32 weights back, quantize them, and upload the copies. */
    quantizeMs: number;
    digests: { total: number; matched: number; firstMismatch: string | null };
    passes: { label: string; result: PromptResult }[];
    greedy: GreedyResult;
  }[];
  /**
   * Settings switched in the middle of greedy generation, as the demo page does it. At fp32,
   * with the cache, the logits option, and the kernels switched on and back off at fixed
   * tokens, the output has to be the plain greedy run's and PyTorch's.
   */
  switching: { switches: { at: number; to: string }[]; tokens: number; matchedTorch: number; matchedPlain: number };
  /**
   * The weight precision switched mid-generation. There is no PyTorch run that changes
   * weights halfway, so each stretch is compared with a fresh run at that precision started
   * from the text before it: equal tokens mean the switch left nothing of the old precision behind.
   */
  precisionSwitching: { at: number; precision: Precision; tokens: number; matched: number }[];
  /** Speculative decoding: the same tokens with drafting on and off, and the row-by-row guarantee under it. */
  speculative: SpeculativeReport;
  /** A pass handed to the GPU a few kernels at a time, as the demo page hands over slow many-row passes, against the same pass handed over whole: the logits, bit for bit. */
  stepwise: { settings: string; kernelsPerSubmit: number; rows: number; values: number; different: number }[];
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
  const cachedSteps = async (prompt: (typeof manifest.prompts)[number], precision: Precision = "fp32") => {
    const ids = prompt.token_ids;
    const prefillLength = prompt.name === "short" ? 3 : 5;
    say("KV cache (matmul " + engine.options.matmul + " / " + engine.options.matvec + ", others " + engine.options.others + '), "' + prompt.name + '": prefill of ' + prefillLength + ", then " + (ids.length - prefillLength) + " decode steps…");
    engine.reset();
    const steps: { start: number; trace: Map<string, TracedTensor> }[] = [{ start: 0, trace: (await engine.extend(ids.slice(0, prefillLength), { trace: true })).trace! }];
    for (let t = prefillLength; t < ids.length; t++) steps.push({ start: t, trace: (await engine.extend([ids[t]], { trace: true })).trace! });
    return {
      label: prompt.name + ": prefill of " + prefillLength + ", then " + (ids.length - prefillLength) + " one-token decode steps",
      result: comparePrompt(prompt, await loadReferenceTensors(prompt, precision), assembleRows(prompt.tensors, steps)),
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
  const promptIds = manifest.prompts.find((p) => p.name === manifest.greedy.prompt)!.token_ids;
  const greedyRun = async (options: EngineOptions, g: Manifest["greedy"] = manifest.greedy): Promise<GreedyResult> => {
    await engine.setOptions(options);
    const got: number[] = [];
    for await (const token of generate(engine, promptIds, { maxNewTokens: g.new_token_ids.length, temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false })) {
      got.push(token.id);
    }
    const step = got.findIndex((id, i) => id !== g.new_token_ids[i]);
    return {
      ids: got,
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
  // The engine as it is set, against one precision's reference: on both prompts the full pass,
  // a cached prefill of the whole prompt, and a short prefill followed by one-token decode steps.
  const allPasses = async (name: string, from: Manifest, precision: Precision = "fp32") => {
    const passes: { label: string; result: PromptResult }[] = [];
    for (const prompt of from.prompts) {
      const reference = await loadReferenceTensors(prompt, precision);
      say("Kernels " + name + ', "' + prompt.name + '": full forward pass…');
      const { trace } = await engine.forward(prompt.token_ids, { trace: true });
      passes.push({ label: prompt.name + ": full forward pass", result: comparePrompt(prompt, reference, trace!) });
      say("Kernels " + name + ', "' + prompt.name + '": prefill of the whole prompt with the KV cache…');
      engine.reset();
      const prefill = await engine.extend(prompt.token_ids, { trace: true });
      passes.push({ label: prompt.name + ": prefill of all " + prompt.token_ids.length + " tokens with the cache", result: comparePrompt(prompt, reference, prefill.trace!) });
      passes.push(await cachedSteps(prompt, precision));
    }
    return passes;
  };
  const kernels: CompareReport["kernels"] = [];
  for (const { name, options } of variants) {
    await engine.setOptions(options);
    const passes = await allPasses(name, manifest);
    say("Kernels " + name + ": greedy generation with the KV cache…");
    kernels.push({ name, passes, greedy: await greedyRun({ ...options, logits: "last", kvCache: true }) });
  }

  const quantized: CompareReport["quantized"] = [];
  for (const precision of PRECISIONS.filter((p) => p !== "fp32")) {
    const options: EngineOptions = { ...BASELINE_OPTIONS, matmul: "blocked", matvec: "split", others: "fast", precision };
    say("Quantizing the weights to " + precision + "…");
    await engine.setOptions(options);
    const own = await loadManifest(precision);
    own.prompts = withFp32RoundingScale(own.prompts, manifest.prompts);
    const expected = own.quantized_sha256 ?? {};
    const got = await engine.quantizedDigests();
    const names = [...new Set([...Object.keys(expected), ...Object.keys(got)])];
    const mismatched = names.filter((name) => got[name] !== expected[name]);
    const passes = await allPasses(precision, own, precision);
    say("Weights " + precision + ": greedy generation with the KV cache…");
    quantized.push({
      precision,
      quantizeMs: engine.quantizeMs,
      digests: { total: names.length, matched: names.length - mismatched.length, firstMismatch: mismatched[0] ?? null },
      passes,
      greedy: await greedyRun({ ...options, logits: "last", kvCache: true }, own.greedy),
    });
  }

  say("Switching settings in the middle of greedy generation…");
  const greedyOptions = { temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false };
  const everyKernel: EngineOptions = { ...BASELINE_OPTIONS, matmul: "blocked", matvec: "split", others: "fast", logits: "last", kvCache: true };
  // Starts with one set of options and switches to each scheduled set once that many tokens exist.
  const liveRun = async (start: EngineOptions, schedule: { at: number; options: EngineOptions }[], tokens: number) => {
    await engine.setOptions(start);
    const got: number[] = [];
    for await (const token of generate(engine, promptIds, { ...greedyOptions, maxNewTokens: tokens })) {
      got.push(token.id);
      const next = schedule.find((entry) => entry.at === got.length);
      if (next) await engine.setOptions(next.options, true);
    }
    return got;
  };
  const cachedNaive: EngineOptions = { ...BASELINE_OPTIONS, logits: "last", kvCache: true };
  const kernelSchedule = [
    { at: 6, to: "logits for the last position only", options: { ...BASELINE_OPTIONS, logits: "last" as const } },
    { at: 12, to: "KV cache on", options: cachedNaive },
    { at: 20, to: "blocked matmul for many rows", options: { ...cachedNaive, matmul: "blocked" as const } },
    { at: 26, to: "split matmul for one row", options: { ...cachedNaive, matmul: "blocked" as const, matvec: "split" as const } },
    { at: 32, to: "fast layernorm and attention", options: everyKernel },
    { at: 40, to: "KV cache off", options: { ...everyKernel, kvCache: false } },
    { at: 46, to: "KV cache on", options: everyKernel },
    { at: 52, to: "naive kernels", options: cachedNaive },
    { at: 58, to: "the naive baseline", options: BASELINE_OPTIONS },
  ];
  const expectedGreedy = manifest.greedy.new_token_ids;
  const switched = await liveRun(BASELINE_OPTIONS, kernelSchedule, expectedGreedy.length);
  const sameUntil = (a: number[], b: number[]) => {
    const first = a.findIndex((id, i) => id !== b[i]);
    return first === -1 ? a.length : first;
  };
  const switching: CompareReport["switching"] = { switches: kernelSchedule.map(({ at, to }) => ({ at, to })), tokens: expectedGreedy.length, matchedTorch: sameUntil(switched, expectedGreedy), matchedPlain: sameUntil(switched, greedy.ids) };

  say("Switching the weight precision in the middle of greedy generation…");
  engine.retainQuantized = true;
  const stretch = 16;
  const stretches: { at: number; precision: Precision }[] = [
    { at: 0, precision: "fp32" },
    { at: stretch, precision: "int8" },
    { at: 2 * stretch, precision: "fp16" },
    { at: 3 * stretch, precision: "int8-mixed" },
  ];
  const mixedPrecision = await liveRun(everyKernel, stretches.slice(1).map(({ at, precision }) => ({ at, options: { ...everyKernel, precision } })), stretches.length * stretch);
  const precisionSwitching: CompareReport["precisionSwitching"] = [];
  for (const { at, precision } of stretches) {
    await engine.setOptions({ ...everyKernel, precision });
    const fresh: number[] = [];
    for await (const token of generate(engine, [...promptIds, ...mixedPrecision.slice(0, at)], { ...greedyOptions, maxNewTokens: stretch })) fresh.push(token.id);
    precisionSwitching.push({ at, precision, tokens: stretch, matched: sameUntil(mixedPrecision.slice(at, at + stretch), fresh) });
  }
  engine.retainQuantized = false;

  const speculative = await speculativeChecks(engine, manifest.prompts.find((p) => p.name === "long")!.token_ids, { name: manifest.greedy.prompt, token_ids: promptIds, new_token_ids: expectedGreedy }, say);

  say("Passes handed to the GPU a few kernels at a time against the same passes handed over whole…");
  const stepwise: CompareReport["stepwise"] = [];
  const longIds = manifest.prompts.find((p) => p.name === "long")!.token_ids;
  for (const [settings, options] of [
    ["naive baseline, no cache, fp32", BASELINE_OPTIONS],
    ["every kernel, cache prefill, fp32", everyKernel],
    ["every kernel, cache prefill, int8-mixed", { ...everyKernel, precision: "int8-mixed" }],
  ] as [string, typeof BASELINE_OPTIONS][]) {
    await engine.setOptions(options);
    const logitsOf = async (kernelsPerSubmit?: number) => {
      engine.reset();
      const { logits } = options.kvCache ? await engine.extend(longIds, { kernelsPerSubmit }) : await engine.forward(longIds, { kernelsPerSubmit });
      return new Uint32Array(logits.buffer, logits.byteOffset, logits.length);
    };
    const whole = await logitsOf();
    // The demo page's own setting, and the finest split there is.
    for (const kernelsPerSubmit of [DEMO_KERNELS_PER_SUBMIT, 1]) {
      const split = await logitsOf(kernelsPerSubmit);
      stepwise.push({ settings, kernelsPerSubmit, rows: longIds.length, values: whole.length, different: whole.reduce((count, bits, i) => count + (bits === split[i] ? 0 : 1), 0) });
    }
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
    quantized,
    switching,
    precisionSwitching,
    speculative,
    stepwise,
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
      quantized.every((q) => q.digests.total > 0 && q.digests.matched === q.digests.total && q.passes.every((p) => p.result.pass) && q.greedy.divergence === null) &&
      switching.matchedTorch === switching.tokens &&
      switching.matchedPlain === switching.tokens &&
      precisionSwitching.every((s) => s.matched === s.tokens) &&
      speculative.pass &&
      stepwise.every((s) => s.different === 0) &&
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
  html += "<h2>Settings switched while generating: " + mark(report.switching.matchedTorch === report.switching.tokens && report.switching.matchedPlain === report.switching.tokens && report.precisionSwitching.every((s) => s.matched === s.tokens)) + "</h2>";
  html += "<p>Greedy at fp32, starting from the naive baseline and switching at fixed tokens (" + report.switching.switches.map((s) => "at " + s.at + ": " + escapeHtml(s.to)).join("; ") + "): " + report.switching.matchedTorch + " of " + report.switching.tokens + " tokens match PyTorch and " + report.switching.matchedPlain + " match the plain greedy run " + mark(report.switching.matchedTorch === report.switching.tokens && report.switching.matchedPlain === report.switching.tokens) + ".</p>";
  html += "<p>Weight precision switched every " + report.precisionSwitching[0].tokens + " tokens with everything else on; each stretch against a fresh run at that precision from the text before it: " + report.precisionSwitching.map((s) => s.precision + " from token " + s.at + ", " + s.matched + " of " + s.tokens + " " + mark(s.matched === s.tokens)).join("; ") + ".</p>";
  html += "<p>A pass handed to the GPU a few kernels at a time, as the demo page hands over slow many-row passes, against the same pass handed over whole, bit for bit: " + report.stepwise.map((s) => s.settings + ", " + s.rows + " rows, " + s.kernelsPerSubmit + " at a time, " + (s.different === 0 ? "identical" : s.different + " of " + s.values + " logits differ") + " " + mark(s.different === 0)).join("; ") + ".</p>";
  const sp = report.speculative;
  html += "<h2>Speculative decoding: " + mark(sp.pass) + "</h2>";
  html += "<p>Every row of a pass over several rows against the same row in a pass of its own, bit for bit: " + sp.rows.filter((r) => r.different === 0).length + " of " + sp.rows.length + " cases identical (" + sp.rows.reduce((total, r) => total + r.values, 0).toLocaleString("en-US") + " logits compared, " + sp.rows.reduce((total, r) => total + r.different, 0).toLocaleString("en-US") + " different).</p>";
  html += "<table><tr><th>generation</th><th>prompt</th><th>settings</th><th>tokens</th><th>off = PyTorch</th><th>on = PyTorch</th><th>on = off</th><th>drafts accepted</th><th>rejections</th></tr>";
  for (const g of sp.greedy) html += "<tr><td>greedy</td><td>" + escapeHtml(g.prompt) + "</td><td>" + g.settings + "</td><td>" + g.tokens + "</td><td>" + g.matchedTorchOff + "</td><td>" + g.matchedTorchOn + "</td><td>" + g.matchedOnOff + "</td><td>" + g.accepted + " of " + g.drafted + "</td><td>" + g.rejections + "</td></tr>";
  for (const s of sp.sampled) html += "<tr><td>seeded sampling</td><td>" + escapeHtml(s.prompt) + "</td><td>" + s.settings + "</td><td>" + s.tokens + "</td><td></td><td></td><td>" + s.matched + "</td><td>" + s.accepted + " of " + s.drafted + "</td><td>" + s.rejections + "</td></tr>";
  html += "<tr><td>seeded sampling, context slides " + sp.sliding.slides + " times</td><td>" + escapeHtml(sp.sliding.prompt) + "</td><td>" + sp.sliding.settings + "</td><td>" + sp.sliding.tokens + "</td><td></td><td></td><td>" + sp.sliding.matched + "</td><td>" + sp.sliding.accepted + " of " + sp.sliding.drafted + "</td><td></td></tr>";
  html += "</table>";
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
  html += "<h2>Quantized weights: " + mark(report.quantized.every((q) => q.digests.matched === q.digests.total && q.passes.every((p) => p.result.pass) && q.greedy.divergence === null)) + "</h2>";
  html += "<p>Each precision runs with the blocked and split matmuls and the fast kernels, and is compared with PyTorch running the same quantized weights, by the same rule, with each tensor's rounding scale taken as the larger of the fp32-to-fp64 gaps measured with the quantized weights and with the fp32 weights. The first row checks that the weights on the GPU are byte for byte the ones PyTorch used (SHA-256 of every quantized tensor), so what is left to differ is the kernels.</p>";
  html += "<table><tr><th>weights</th><th>pass</th><th>tensors within tolerance</th><th>worst tensor</th><th>% of its tolerance</th><th>top-1, top-5</th><th>argmax</th><th></th></tr>";
  for (const q of report.quantized) {
    html += "<tr><td>" + q.precision + "</td><td>quantized weights identical to PyTorch's</td><td colspan=5>" + q.digests.matched + " of " + q.digests.total + " tensors" + (q.digests.firstMismatch ? ", first mismatch " + escapeHtml(q.digests.firstMismatch) : "") + " (quantized in " + (q.quantizeMs / 1000).toFixed(1) + " s)</td><td>" + mark(q.digests.total > 0 && q.digests.matched === q.digests.total) + "</td></tr>";
    for (const { label, result: p } of q.passes) {
      html += "<tr><td>" + q.precision + "</td><td>" + escapeHtml(label) + "</td><td>" + p.rows.filter((r) => r.pass).length + "/" + p.rows.length + "</td><td>" + p.worst.name + "</td><td>" + (p.worst.ratioToTolerance * 100).toFixed(1) + "</td><td>" + mark(p.top1.match && p.top5.match) + "</td><td>" + p.argmaxMatches + "/" + p.tokens + "</td><td>" + mark(p.pass) + "</td></tr>";
    }
    html += "<tr><td>" + q.precision + "</td><td>greedy with the KV cache</td><td colspan=5>" + q.greedy.matched + " of " + q.greedy.tokens + " tokens match PyTorch with the same weights</td><td>" + mark(q.greedy.divergence === null) + "</td></tr>";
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
