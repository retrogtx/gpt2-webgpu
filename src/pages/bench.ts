import { kernelBench, rooflineBench, type KernelBench, type RooflineBench } from "../bench/kernel-lab.ts";
import { BASELINE_OPTIONS, Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
import { argmax } from "../engine/sample.ts";
import { requestGpu, type GpuReport } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { PRECISIONS, type Precision } from "../model/quantize.ts";
import { encode } from "../tokenizer.ts";
import chartUrl from "../../docs/stage2/kv-cache.svg";
import kernelsChartUrl from "../../docs/stage3/kernels.svg";
import othersChartUrl from "../../docs/stage3b/others.svg";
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
  /** Whether the generated ids equal PyTorch's greedy continuation, for as many tokens as the reference holds. Null without a reference. */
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
  /** Bytes of model weights one decode step reads: every matmul reads its whole weight matrix once. */
  weightBytesPerToken: number;
  /** Bytes of cached keys and values one decode step reads per position already in the cache. */
  cacheBytesPerPosition: number;
}

export type BenchReport = GenerateBench | PrefillBench | BreakdownBench | KernelBench | RooflineBench;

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
  const manifest = await fetch("/reference/manifest.json");
  if (manifest.ok) {
    const expected: number[] = (await manifest.json()).greedy.new_token_ids;
    referenceTokensChecked = Math.min(expected.length, tokenIds.length);
    matchesReference = expected.slice(0, referenceTokensChecked).every((id, i) => id === tokenIds[i]);
  }
  return { mode: "generate", gpu, options: engine.options, prompt: BENCH_PROMPT, promptTokens: prompt.length, tokens, runs, tokenIds, matchesReference, referenceTokensChecked };
}

async function prefillBench(engine: Engine, gpu: GpuReport): Promise<PrefillBench> {
  const lengths = (query.get("lengths") ?? "8,32,128,256,512,1000").split(",").map(Number);
  const reps = Number(query.get("reps") ?? 5);
  // Timing does not depend on what the tokens say, so the prompt is the benchmark sentence repeated.
  const text = encode(` ${BENCH_PROMPT}`.repeat(Math.ceil(Math.max(...lengths) / 8) + 1));
  // A config is baseline, last, or kv-cache, optionally followed by + and the matmul kernel
  // for many rows, and then by +fast for the fast layernorm and attention kernels. The one-row kernel stays naive, so a difference is the many-row kernels'.
  const bases: Record<string, EngineOptions> = { baseline: BASELINE_OPTIONS, last: { ...BASELINE_OPTIONS, logits: "last" }, "kv-cache": { ...BASELINE_OPTIONS, logits: "last", kvCache: true } };
  const configs: PrefillBench["configs"] = (query.get("configs") ?? "kv-cache,kv-cache+tiled,kv-cache+blocked").split(",").map((name) => {
    const [base, kernel, others] = name.split("+");
    if (!(base in bases) || (others !== undefined && others !== "fast")) throw new Error("Unknown prefill config " + name);
    return { name, options: { ...bases[base], matmul: kernelName(kernel ?? null), others: others ? "fast" : "naive" }, ms: [], profiles: [] };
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
  const { weights } = engine;
  const { nEmbd, nLayer } = weights.config;
  // Every block parameter, the whole embedding table (the output head multiplies by all of
  // it), the final layernorm, and one row of position embeddings.
  const weightBytesPerToken = weights.blocks.reduce((total, block) => total + Object.values(block).reduce((sum, buffer: GPUBuffer) => sum + buffer.size, 0), 0) + weights.wte.size + weights.lnFWeight.size + weights.lnFBias.size + nEmbd * 4;
  return { mode: "breakdown", gpu, options: engine.options, points, readbackOnlyMs, emptySubmitMs, dispatchesPerStep, weightBytesPerToken, cacheBytesPerPosition: nLayer * 2 * nEmbd * 4 };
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
  return generateBench(engine, gpu);
}

document.querySelector<HTMLImageElement>("#chart")!.src = chartUrl;
document.querySelector<HTMLImageElement>("#kernels-chart")!.src = kernelsChartUrl;
document.querySelector<HTMLImageElement>("#others-chart")!.src = othersChartUrl;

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
        status.textContent = `Done (KV cache ${report.options.kvCache ? "on" : "off"}, logits ${report.options.logits}, matmul ${report.options.matmul} / ${report.options.matvec}, layernorm and attention ${report.options.others}). ${lines.join("; ")}`;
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
  status.innerHTML = 'Not running. Run 256 tokens with the KV cache: <a href="?run=1&kv=1&logits=last&tokens=256&runs=1">naive matmul</a>, or <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&tokens=256&runs=1">blocked for prefill and split for decode</a>, or <a href="?run=1&kv=1&logits=last&matmul=blocked&matvec=split&others=fast&tokens=256&runs=1">those with the fast layernorm and attention kernels</a>. <a href="?mode=kernels">Time every kernel alone</a>. Or use <code>pnpm bench</code> for the full set.';
}
