import { Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { requestGpu, type GpuReport } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { encode } from "../tokenizer.ts";
import { escapeHtml, gpuPanel } from "./gpu-panel.ts";

export const BENCH_PROMPT = "Hello, I'm a language model,";

export interface BenchReport {
  gpu: GpuReport;
  options: EngineOptions;
  prompt: string;
  promptTokens: number;
  tokens: number;
  /** Per run, the wall-clock milliseconds of each generated token in order. */
  runs: number[][];
  tokenIds: number[];
  /** Whether the generated ids equal PyTorch's greedy continuation, for as many tokens as the reference holds. Null without a reference. */
  matchesReference: boolean | null;
  referenceTokensChecked: number;
}

declare global {
  interface Window {
    __bench?: BenchReport;
    __error?: string;
  }
}

const status = document.querySelector<HTMLParagraphElement>("#status")!;
const out = document.querySelector<HTMLDivElement>("#out")!;

async function run(): Promise<BenchReport> {
  const query = new URLSearchParams(location.search);
  const tokens = Number(query.get("tokens") ?? 256);
  const runCount = Number(query.get("runs") ?? 3);
  const options: EngineOptions = { matmul: "naive", logits: query.get("logits") === "last" ? "last" : "all", kvCache: query.get("kv") === "1" };

  const { device, report: gpu } = await requestGpu();
  out.innerHTML = gpuPanel(gpu);
  device.addEventListener("uncapturederror", (event) => {
    window.__error = event.error.message;
  });
  status.textContent = "Loading weights…";
  const engine = await Engine.create(device, await loadModel(device), options);
  const prompt = encode(BENCH_PROMPT);
  const sampling = { temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false };

  // Untimed warm-up: the first dispatch of each pipeline pays for shader compilation.
  for await (const _ of generate(engine, prompt, { ...sampling, maxNewTokens: 2 })) void _;

  const runs: number[][] = [];
  let tokenIds: number[] = [];
  for (let r = 0; r < runCount; r++) {
    const ms: number[] = [];
    tokenIds = [];
    for await (const token of generate(engine, prompt, { ...sampling, maxNewTokens: tokens })) {
      ms.push(token.ms);
      tokenIds.push(token.id);
      status.textContent = `Run ${r + 1}/${runCount}: token ${ms.length}/${tokens}, ${token.ms.toFixed(0)} ms`;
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
  return { gpu, options, prompt: BENCH_PROMPT, promptTokens: prompt.length, tokens, runs, tokenIds, matchesReference, referenceTokensChecked };
}

run().then(
  (report) => {
    const seconds = report.runs.map((ms) => ms.reduce((a, b) => a + b, 0) / 1000);
    status.textContent = `Done. ${report.tokens} tokens per run; tokens/sec per run: ${seconds.map((s) => (report.tokens / s).toFixed(2)).join(", ")}`;
    window.__bench = report;
  },
  (error: unknown) => {
    const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
    status.outerHTML = `<p class="error">${escapeHtml(message)}</p>`;
    window.__error = message;
  },
);
