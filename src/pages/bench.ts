import { kernelBench, rooflineBench, type KernelBench, type RooflineBench } from "../bench/kernel-lab.ts";
import { BASELINE_OPTIONS, Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
import { argmax } from "../engine/sample.ts";
import { requestGpu, type GpuReport } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { PRECISIONS, type Precision } from "../model/quantize.ts";
import { parseSafetensors, tensorF32 } from "../safetensors.ts";
import { decode, encode } from "../tokenizer.ts";
import chartUrl from "../../docs/stage2/kv-cache.svg";
import kernelsChartUrl from "../../docs/stage3/kernels.svg";
import othersChartUrl from "../../docs/stage3b/others.svg";
import precisionChartUrl from "../../docs/stage4/precision.svg";
import { escapeHtml, gpuPanel } from "./gpu-panel.ts";

export const BENCH_PROMPT = "Hello, I'm a language model,";

/** ?mode=generate (default): greedy generation, timed per token. */
export interface GenerateBench {
  mode: "generate";
  gpu: GpuReport;
  options: EngineOptions;
  prompt: string;
  promptTokens: number;
  tokens: number;
  /** Per run, the wall-clock milliseconds of each generated token in order. The first is the prefill. */
  runs: number[][];
  tokenIds: number[];
  weights: WeightBytes;
  /** Whether the generated ids equal the greedy continuation of PyTorch running the same weights, for as many tokens as the reference holds. Null without a reference. */
  matchesReference: boolean | null;
  referenceTokensChecked: number;
}

/** ?mode=prefill: one pass over prompts of several lengths, for each configuration. */
export interface PrefillBench {
  mode: "prefill";
  gpu: GpuReport;
  lengths: number[];
  reps: number;
  /**
   * ms[lengthIndex][rep]: wall-clock milliseconds from starting the pass to holding the last position's logits.
   * profiles[lengthIndex]: GPU nanoseconds per kernel for one more, untimed-by-the-clock pass; empty without timestamp queries.
   */
  configs: { name: string; options: EngineOptions; ms: number[][]; profiles: { name: string; ns: number }[][] }[];
}

/** ?mode=breakdown: where the time of one cached decode step goes, at several cache lengths. */
export interface BreakdownBench {
  mode: "breakdown";
  gpu: GpuReport;
  options: EngineOptions;
  points: {
    cacheLength: number;
    /** Ordinary decode steps: whole step, JavaScript up to submit, and waiting for the readback. */
    stepMs: number[];
    encodeMs: number[];
    waitMs: number[];
    /** The same step with every dispatch emptied: uniform writes, encoding, submission, empty passes, readback. */
    emptyStepMs: number[];
    emptyEncodeMs: number[];
    /** Per profiled step: GPU nanoseconds per kernel, and from the first kernel's start to the last one's end. */
    profiles: { name: string; ns: number }[][];
    gpuSpanNs: number[];
  }[];
  /** Copying one row of logits to a mappable buffer and mapping it, with no kernels at all. */
  readbackOnlyMs: number[];
  /** Submitting an empty command buffer and waiting for onSubmittedWorkDone. */
  emptySubmitMs: number[];
  dispatchesPerStep: number;
  weights: WeightBytes;
  /** Bytes of model weights one decode step reads: every matmul reads its whole weight matrix once. */
  weightBytesPerToken: number;
  /** Bytes of cached keys and values one decode step reads per position already in the cache. */
  cacheBytesPerPosition: number;
}

/** GPU memory for the weights at the engine's precision. */
export interface WeightBytes {
  /** What the kernels read: the model's size if only this precision were kept. */
  model: number;
  /** The quantized copies, which sit beside the fp32 weights. Zero at fp32. */
  quantizedCopies: number;
  /** Everything resident: the fp32 weights and the copies. */
  resident: number;
  /** What one decode step reads: every matmul reads its whole matrix once. */
  perDecodeToken: number;
  /** Milliseconds it took to make the copies: read the fp32 weights back, quantize, upload. */
  quantizeMs: number;
}

/** ?mode=quality: what each precision does to the model's output, over the passages of python/dump_quality.py. */
export interface QualityBench {
  mode: "quality";
  gpu: GpuReport;
  /** The engine's options apart from the precision. */
  options: EngineOptions;
  passages: { name: string; tokens: number }[];
  /** Positions where a next token is predicted and scored: every position but each passage's last. */
  positions: number;
  greedyTokens: number;
  precisions: {
    precision: Precision;
    weights: WeightBytes;
    /** exp of the mean negative log-likelihood of the true next token. */
    perplexity: number;
    /** Positions whose top-1 token is the same as the fp32 engine's, fp32 PyTorch's, and PyTorch's with the same quantized weights. */
    top1: { engineFp32: number; torchFp32: number; torchSame: number };
    /** Absolute logit error over every position and vocabulary entry, against the fp32 engine and against fp32 PyTorch. */
    logitError: { engineFp32: { max: number; mean: number }; torchFp32: { max: number; mean: number } };
    /**
     * The error against the fp32 engine once each position's mean difference is taken out. A
     * shift of every logit at a position by the same amount changes no probability.
     */
    centredLogitError: { max: number; mean: number };
    /** What python/dump_quality.py measured for PyTorch with the same weights. */
    torch: { perplexity: number; top1AgreementWithFp32: number; maxLogitErr: number; meanLogitErr: number };
    /** Greedy generation with the cache: how many tokens equal the fp32 engine's before the first one that differs. */
    greedy: { prompt: string; matched: number; text: string }[];
  }[];
}

export type BenchReport = GenerateBench | PrefillBench | BreakdownBench | QualityBench | KernelBench | RooflineBench;

declare global {
  interface Window {
    __bench?: BenchReport;
    __error?: string;
  }
}

const status = document.querySelector<HTMLParagraphElement>("#status")!;
const out = document.querySelector<HTMLDivElement>("#out")!;
const query = new URLSearchParams(location.search);
const kernelName = (value: string | null): MatmulName => {
  if (value === null) return "naive";
  if (!(value in MATMUL_KERNELS)) throw new Error("Unknown matmul kernel " + value);
  return value as MatmulName;
};
const precisionName = (value: string | null): Precision => {
  if (value === null) return "fp32";
  if (!PRECISIONS.includes(value as Precision)) throw new Error("Unknown precision " + value);
  return value as Precision;
};
const options: EngineOptions = {
  matmul: kernelName(query.get("matmul")),
  matvec: kernelName(query.get("matvec")),
  others: query.get("others") === "fast" ? "fast" : "naive",
  logits: query.get("logits") === "last" ? "last" : "all",
  kvCache: query.get("kv") === "1",
  precision: precisionName(query.get("precision")),
};
const greedy = { temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false };

function weightBytes(engine: Engine): WeightBytes {
  const { weights } = engine;
  const { nEmbd } = weights.config;
  // Every block parameter, the whole token table (the output head multiplies by all of it),
  // the final layernorm, and one row of position embeddings.
  const perDecodeToken = weights.blocks.reduce((total, block) => total + Object.values(block).reduce((sum, buffer: GPUBuffer) => sum + engine.storedBytes(buffer), 0), 0) + engine.storedBytes(weights.wte) + weights.lnFWeight.size + weights.lnFBias.size + nEmbd * 4;
  return { model: engine.weightBytes, quantizedCopies: engine.quantizedBytes, resident: weights.bytes + engine.quantizedBytes, perDecodeToken, quantizeMs: engine.options.precision === "fp32" ? 0 : engine.quantizeMs };
}

async function warmUp(engine: Engine, prompt: number[]) {
  // Untimed: the first dispatch of each pipeline pays for shader compilation.
  for await (const _ of generate(engine, prompt, { ...greedy, maxNewTokens: 2 })) void _;
}

async function generateBench(engine: Engine, gpu: GpuReport): Promise<GenerateBench> {
  const tokens = Number(query.get("tokens") ?? 256);
  const runCount = Number(query.get("runs") ?? 3);
  const prompt = encode(BENCH_PROMPT);
  await warmUp(engine, prompt);

  const runs: number[][] = [];
  let tokenIds: number[] = [];
  for (let r = 0; r < runCount; r++) {
    const ms: number[] = [];
    tokenIds = [];
    for await (const token of generate(engine, prompt, { ...greedy, maxNewTokens: tokens })) {
      ms.push(token.ms);
      tokenIds.push(token.id);
      if (ms.length % 8 === 0) status.textContent = `Run ${r + 1}/${runCount}: token ${ms.length}/${tokens}, ${token.ms.toFixed(1)} ms`;
    }
    runs.push(ms);
  }

  let matchesReference: boolean | null = null;
  let referenceTokensChecked = 0;
  const { precision } = engine.options;
  const manifest = await fetch("/reference/" + (precision === "fp32" ? "" : precision + "/") + "manifest.json");
  if (manifest.ok) {
    const expected: number[] = (await manifest.json()).greedy.new_token_ids;
    referenceTokensChecked = Math.min(expected.length, tokenIds.length);
    matchesReference = expected.slice(0, referenceTokensChecked).every((id, i) => id === tokenIds[i]);
  }
  return { mode: "generate", gpu, options: engine.options, prompt: BENCH_PROMPT, promptTokens: prompt.length, tokens, runs, tokenIds, weights: weightBytes(engine), matchesReference, referenceTokensChecked };
}

async function prefillBench(engine: Engine, gpu: GpuReport): Promise<PrefillBench> {
  const lengths = (query.get("lengths") ?? "8,32,128,256,512,1000").split(",").map(Number);
  const reps = Number(query.get("reps") ?? 5);
  // Timing does not depend on what the tokens say, so the prompt is the benchmark sentence repeated.
  const text = encode(` ${BENCH_PROMPT}`.repeat(Math.ceil(Math.max(...lengths) / 8) + 1));
  // A config is baseline, last, or kv-cache, optionally followed by + and the matmul kernel
  // for many rows, then by +fast for the fast layernorm and attention kernels, then by + and
  // a weight precision. The one-row kernel stays naive, so a difference is the many-row
  // kernels', except that a config naming a precision uses split, which quantized weights need.
  const bases: Record<string, EngineOptions> = { baseline: BASELINE_OPTIONS, last: { ...BASELINE_OPTIONS, logits: "last" }, "kv-cache": { ...BASELINE_OPTIONS, logits: "last", kvCache: true } };
  const configs: PrefillBench["configs"] = (query.get("configs") ?? "kv-cache,kv-cache+tiled,kv-cache+blocked").split(",").map((name) => {
    const [base, kernel, others, precision] = name.split("+");
    if (!(base in bases) || (others !== undefined && others !== "fast")) throw new Error("Unknown prefill config " + name);
    return { name, options: { ...bases[base], matmul: kernelName(kernel ?? null), matvec: precision ? "split" : "naive", others: others ? "fast" : "naive", precision: precisionName(precision ?? null) }, ms: [], profiles: [] };
  });
  for (const config of configs) {
    await engine.setOptions(config.options);
    await warmUp(engine, text.slice(0, 8));
    for (const length of lengths) {
      const prompt = text.slice(0, length);
      const ms: number[] = [];
      for (let r = 0; r < reps; r++) {
        status.textContent = `Prefill, ${config.name}: ${length} tokens, repetition ${r + 1}/${reps}`;
        engine.reset();
        const start = performance.now();
        await (config.options.kvCache ? engine.extend(prompt) : engine.forward(prompt));
        ms.push(performance.now() - start);
      }
      config.ms.push(ms);
      engine.reset();
      config.profiles.push(engine.device.features.has("timestamp-query") ? (await (config.options.kvCache ? engine.extend(prompt, { profile: true }) : engine.forward(prompt, { profile: true }))).profile! : []);
    }
  }
  return { mode: "prefill", gpu, lengths, reps, configs };
}

async function breakdownBench(engine: Engine, gpu: GpuReport, device: GPUDevice): Promise<BreakdownBench> {
  const cacheLengths = (query.get("lengths") ?? "16,100,250,500,980").split(",").map(Number);
  await engine.setOptions({ ...options, logits: "last", kvCache: true });
  const prompt = encode(BENCH_PROMPT);
  await warmUp(engine, prompt);

  // Fixed costs that involve no kernels.
  const vocabBytes = engine.weights.config.vocabSize * 4;
  const source = device.createBuffer({ size: vocabBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const target = device.createBuffer({ size: vocabBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const readbackOnlyMs: number[] = [];
  const emptySubmitMs: number[] = [];
  for (let i = 0; i < 40; i++) {
    let start = performance.now();
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, target, 0, vocabBytes);
    device.queue.submit([encoder.finish()]);
    await target.mapAsync(GPUMapMode.READ);
    new Float32Array(target.getMappedRange().slice(0));
    target.unmap();
    readbackOnlyMs.push(performance.now() - start);

    start = performance.now();
    device.queue.submit([device.createCommandEncoder().finish()]);
    await device.queue.onSubmittedWorkDone();
    emptySubmitMs.push(performance.now() - start);
  }

  engine.reset();
  const ids = [...prompt];
  let logits = (await engine.extend(ids)).logits;
  const step = async (runOptions: Parameters<Engine["extend"]>[1] = {}) => {
    ids.push(argmax(logits));
    const start = performance.now();
    const result = await engine.extend([ids[ids.length - 1]], runOptions);
    logits = result.logits;
    return { ms: performance.now() - start, result };
  };

  const points: BreakdownBench["points"] = [];
  let dispatchesPerStep = 0;
  for (const cacheLength of cacheLengths) {
    status.textContent = `Breakdown: advancing the cache to ${cacheLength} positions`;
    while (engine.cachedLength < cacheLength) await step();
    const point: BreakdownBench["points"][number] = { cacheLength, stepMs: [], encodeMs: [], waitMs: [], emptyStepMs: [], emptyEncodeMs: [], profiles: [], gpuSpanNs: [] };
    for (let i = 0; i < 24; i++) {
      const { ms, result } = await step();
      point.stepMs.push(ms);
      point.encodeMs.push(result.cpu.encodeMs);
      point.waitMs.push(result.cpu.waitMs);
    }
    for (let i = 0; i < 24; i++) {
      const start = performance.now();
      const result = await engine.extend([ids[ids.length - 1]], { skipCompute: true });
      point.emptyStepMs.push(performance.now() - start);
      point.emptyEncodeMs.push(result.cpu.encodeMs);
    }
    for (let i = 0; i < 8; i++) {
      const { result } = await step({ profile: true });
      point.profiles.push(result.profile!);
      point.gpuSpanNs.push(result.gpuSpanNs!);
      dispatchesPerStep = result.profile!.length;
    }
    points.push(point);
  }
  const { nEmbd, nLayer } = engine.weights.config;
  const bytes = weightBytes(engine);
  return { mode: "breakdown", gpu, options: engine.options, points, readbackOnlyMs, emptySubmitMs, dispatchesPerStep, weights: bytes, weightBytesPerToken: bytes.perDecodeToken, cacheBytesPerPosition: nLayer * 2 * nEmbd * 4 };
}

interface QualityManifest {
  positions: number;
  passages: { name: string; text: string; token_ids: number[] }[];
  pytorch: Record<string, { perplexity: number; top1_agreement_with_fp32: number; max_logit_err_vs_fp32: number; mean_logit_err_vs_fp32: number; top1: number[][]; nll: number[][] }>;
}

async function qualityBench(engine: Engine, gpu: GpuReport): Promise<QualityBench> {
  const precisions = (query.get("precisions") ?? PRECISIONS.join(",")).split(",").map(precisionName);
  if (precisions[0] !== "fp32") throw new Error("The quality run measures against fp32, which has to come first");
  const greedyTokens = Number(query.get("tokens") ?? 200);
  const response = await fetch("/reference/quality/manifest.json");
  if (!response.ok) throw new Error("/reference/quality/manifest.json: HTTP " + response.status + ". Run pnpm reference.");
  const manifest: QualityManifest = await response.json();
  const vocab = engine.weights.config.vocabSize;
  const torchLogits: Float32Array[] = [];
  for (const passage of manifest.passages) {
    status.textContent = "Quality: loading PyTorch's logits for " + passage.name;
    torchLogits.push(tensorF32(parseSafetensors(await (await fetch("/reference/quality/" + passage.name + ".safetensors")).arrayBuffer()), "logits"));
  }
  // Greedy prompts: the benchmark sentence and the opening of each passage.
  const greedyPrompts = [encode(BENCH_PROMPT), ...manifest.passages.map((passage) => passage.token_ids.slice(0, 16))];
  const base: EngineOptions = { ...options, matmul: "blocked", matvec: "split", others: "fast" };

  const engineFp32: { logits: Float32Array; top1: number[] }[] = [];
  const greedyFp32: number[][] = [];
  const results: QualityBench["precisions"] = [];
  for (const precision of precisions) {
    status.textContent = "Quality: preparing " + precision + " weights";
    await engine.setOptions({ ...base, logits: "all", kvCache: false, precision });
    const reference = manifest.pytorch[precision];
    if (!reference) throw new Error("reference/quality has no PyTorch numbers for " + precision + ". Run pnpm reference.");
    let nll = 0;
    const top1 = { engineFp32: 0, torchFp32: 0, torchSame: 0 };
    const error = { engineFp32: { max: 0, sum: 0 }, torchFp32: { max: 0, sum: 0 }, centred: { max: 0, sum: 0 } };
    let elements = 0;
    for (const [p, passage] of manifest.passages.entries()) {
      status.textContent = "Quality: " + precision + ", " + passage.name + " (" + passage.token_ids.length + " tokens)";
      const ids = passage.token_ids;
      const logits = (await engine.forward(ids, { trace: true })).trace!.get("logits")!.data;
      const best: number[] = [];
      for (let t = 0; t < ids.length; t++) {
        const row = logits.subarray(t * vocab, (t + 1) * vocab);
        const at = argmax(row);
        best.push(at);
        if (t === ids.length - 1) break;
        let sumExp = 0;
        for (let v = 0; v < vocab; v++) sumExp += Math.exp(row[v] - row[at]);
        nll += Math.log(sumExp) - (row[ids[t + 1]] - row[at]);
      }
      if (precision === "fp32") engineFp32.push({ logits, top1: best });
      for (const [against, expected] of [["engineFp32", engineFp32[p].logits], ["torchFp32", torchLogits[p]]] as const) {
        const e = error[against];
        for (let i = 0; i < logits.length; i++) {
          const difference = Math.abs(logits[i] - expected[i]);
          if (difference > e.max) e.max = difference;
          e.sum += difference;
        }
      }
      const own = engineFp32[p].logits;
      for (let t = 0; t < ids.length; t++) {
        let shift = 0;
        for (let i = t * vocab; i < (t + 1) * vocab; i++) shift += logits[i] - own[i];
        shift /= vocab;
        for (let i = t * vocab; i < (t + 1) * vocab; i++) {
          const difference = Math.abs(logits[i] - own[i] - shift);
          if (difference > error.centred.max) error.centred.max = difference;
          error.centred.sum += difference;
        }
      }
      elements += logits.length;
      for (let t = 0; t < ids.length - 1; t++) {
        if (best[t] === engineFp32[p].top1[t]) top1.engineFp32++;
        if (best[t] === manifest.pytorch.fp32.top1[p][t]) top1.torchFp32++;
        if (best[t] === reference.top1[p][t]) top1.torchSame++;
      }
    }

    await engine.setOptions({ ...base, logits: "last", kvCache: true, precision });
    const greedyRuns: QualityBench["precisions"][number]["greedy"] = [];
    for (const [g, prompt] of greedyPrompts.entries()) {
      status.textContent = "Quality: " + precision + ", greedy generation " + (g + 1) + "/" + greedyPrompts.length;
      const ids: number[] = [];
      for await (const token of generate(engine, prompt, { ...greedy, maxNewTokens: greedyTokens })) ids.push(token.id);
      if (precision === "fp32") greedyFp32.push(ids);
      const first = ids.findIndex((id, i) => id !== greedyFp32[g][i]);
      greedyRuns.push({ prompt: decode(prompt), matched: first === -1 ? ids.length : first, text: decode(ids) });
    }
    results.push({
      precision,
      weights: weightBytes(engine),
      perplexity: Math.exp(nll / manifest.positions),
      top1,
      logitError: { engineFp32: { max: error.engineFp32.max, mean: error.engineFp32.sum / elements }, torchFp32: { max: error.torchFp32.max, mean: error.torchFp32.sum / elements } },
      centredLogitError: { max: error.centred.max, mean: error.centred.sum / elements },
      torch: { perplexity: reference.perplexity, top1AgreementWithFp32: reference.top1_agreement_with_fp32, maxLogitErr: reference.max_logit_err_vs_fp32, meanLogitErr: reference.mean_logit_err_vs_fp32 },
      greedy: greedyRuns,
    });
  }
  return { mode: "quality", gpu, options: base, passages: manifest.passages.map((passage) => ({ name: passage.name, tokens: passage.token_ids.length })), positions: manifest.positions, greedyTokens, precisions: results };
}

async function run(): Promise<BenchReport> {
  const { device, report: gpu } = await requestGpu();
  out.insertAdjacentHTML("beforeend", gpuPanel(gpu));
  device.addEventListener("uncapturederror", (event) => {
    window.__error = event.error.message;
  });
  const mode = query.get("mode") ?? "generate";
  const say = (text: string) => {
    status.textContent = text;
  };
  // These two use random data, not the model.
  if (mode === "kernels") return kernelBench(device, gpu, query, say);
  if (mode === "roofline") return rooflineBench(device, gpu, query, say);
  status.textContent = "Loading weights…";
  const engine = await Engine.create(device, await loadModel(device), options);
  if (mode === "prefill") return prefillBench(engine, gpu);
  if (mode === "breakdown") return breakdownBench(engine, gpu, device);
  if (mode === "quality") return qualityBench(engine, gpu);
  return generateBench(engine, gpu);
}

document.querySelector<HTMLImageElement>("#chart")!.src = chartUrl;
document.querySelector<HTMLImageElement>("#kernels-chart")!.src = kernelsChartUrl;
document.querySelector<HTMLImageElement>("#others-chart")!.src = othersChartUrl;
document.querySelector<HTMLImageElement>("#precision-chart")!.src = precisionChartUrl;

const median = (values: number[]) => [...values].sort((x, y) => x - y)[Math.floor(values.length / 2)];

/** Shows a kernel-level result in the page; pnpm bench prints the same numbers. */
function renderTable(report: BenchReport) {
  let html = "";
  if (report.mode === "kernels") {
    html += "<table><tr><th>shape</th><th>rows</th><th>kernel</th><th>GPU ms</th><th>multiply-adds, G/s</th><th>weights, GB/s</th><th>GPU ms, cold weights</th><th>max error</th></tr>";
    for (const c of report.cases) {
      const ms = c.gpuMs.length ? median(c.gpuMs) : c.wallMs;
      html += "<tr><td>" + c.shape + "</td><td>" + c.rows + "</td><td>" + c.kernel + "</td><td>" + ms.toFixed(3) + "</td><td>" + ((c.rows * c.k * c.n) / ms / 1e6).toFixed(1) + "</td><td>" + ((c.k * c.n * 4) / ms / 1e6).toFixed(1) + "</td><td>" + (c.coldGpuMs.length ? median(c.coldGpuMs).toFixed(3) : "") + "</td><td>" + c.maxError.toExponential(1) + "</td></tr>";
    }
    html += "</table>";
  } else if (report.mode === "roofline") {
    html += "<table><tr><th>buffer MB</th><th>bytes per invocation</th><th>workgroup size</th><th>invocations</th><th>GPU ms</th><th>GB/s</th></tr>";
    for (const p of report.points) {
      const ms = p.gpuMs.length ? median(p.gpuMs) : p.wallMs;
      html += "<tr><td>" + p.bytes / 1048576 + "</td><td>" + p.run * 16 + "</td><td>" + p.group + "</td><td>" + p.invocations + "</td><td>" + ms.toFixed(3) + "</td><td>" + (p.bytes / ms / 1e6).toFixed(1) + "</td></tr>";
    }
    html += "</table>";
  } else if (report.mode === "quality") {
    const percent = (count: number) => ((count / report.positions) * 100).toFixed(2) + "%";
    html += "<table><tr><th>weights</th><th>model MB</th><th>MB read per decode token</th><th>MB beside fp32</th><th>quantize s</th><th>perplexity</th><th>top-1 = fp32 engine</th><th>top-1 = fp32 PyTorch</th><th>max logit error</th><th>mean logit error</th><th>greedy tokens equal to fp32's, of " + report.greedyTokens + "</th></tr>";
    for (const p of report.precisions) {
      html += "<tr><td>" + p.precision + "</td><td>" + (p.weights.model / 1e6).toFixed(1) + "</td><td>" + (p.weights.perDecodeToken / 1e6).toFixed(1) + "</td><td>" + (p.weights.quantizedCopies / 1e6).toFixed(1) + "</td><td>" + (p.weights.quantizeMs / 1000).toFixed(2) + "</td><td>" + p.perplexity.toFixed(4) + "</td><td>" + percent(p.top1.engineFp32) + "</td><td>" + percent(p.top1.torchFp32) + "</td><td>" + p.logitError.engineFp32.max.toFixed(3) + "</td><td>" + p.logitError.engineFp32.mean.toFixed(4) + "</td><td>" + p.greedy.map((g) => g.matched).join(", ") + "</td></tr>";
    }
    html += "</table>";
  }
  out.insertAdjacentHTML("beforeend", html);
}

// The page only measures when asked to, so opening it to look at the chart costs nothing.
if (query.has("run") || query.has("mode")) {
  run().then(
    (report) => {
      status.textContent = "Done.";
      if (report.mode === "generate") {
        const lines = report.runs.map((ms, i) => `run ${i + 1}: prefill ${ms[0].toFixed(1)} ms, decode ${((ms.length - 1) / (ms.slice(1).reduce((a, b) => a + b, 0) / 1000)).toFixed(2)} tokens/sec over ${ms.length - 1} tokens`);
        status.textContent = `Done (KV cache ${report.options.kvCache ? "on" : "off"}, logits ${report.options.logits}, matmul ${report.options.matmul} / ${report.options.matvec}, layernorm and attention ${report.options.others}, weights ${report.options.precision}). ${lines.join("; ")}`;
      }
      renderTable(report);
      window.__bench = report;
    },
    (error: unknown) => {
      const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
      status.outerHTML = `<p class="error">${escapeHtml(message)}</p>`;
      window.__error = message;
    },
  );
} else {
  status.innerHTML = 'Not running. Run 256 tokens with the KV cache: <a href="?run=1&kv=1&logits=last&tokens=256&runs=1">naive matmul</a>, or <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&tokens=256&runs=1">blocked for prefill and split for decode</a>, or <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&others=fast&tokens=256&runs=1">those with the fast layernorm and attention kernels</a>, and with them the weights stored as <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&others=fast&precision=fp16&tokens=256&runs=1">fp16</a> or <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&others=fast&precision=int8&tokens=256&runs=1">int8</a>. <a href="?mode=quality">Measure memory and quality at every precision</a>. <a href="?mode=kernels">Time every kernel alone</a>. Or use <code>pnpm bench</code> for the full set.';
}
