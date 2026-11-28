// One engine in this page, for scripts/versus.ts: this project's engine, or transformers.js
// on ONNX Runtime Web, on the prompts of docs/comparison/workload.json. Both are timed the
// same way: the clock starts when the engine is handed a prompt's token ids and is read as
// each new token's id reaches JavaScript, so GPU work, readback, and picking the token are
// all inside it. Tokenizing is outside it: every engine is given ids.
import { BASELINE_OPTIONS, Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { NgramDrafter, SPECULATION_DEFAULTS } from "../engine/speculate.ts";
import { requestGpu } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { PRECISIONS, type Precision } from "../model/quantize.ts";

export interface VersusRun {
  prompt: string;
  ids: number[];
  /** When each new token arrived, in milliseconds since the engine was handed the prompt. */
  tokenMs: number[];
}

export interface VersusReport {
  userAgent: string;
  adapter: string;
  versions: Record<string, string>;
  /** WASM threads need a cross-origin isolated page. */
  crossOriginIsolated: boolean;
  loadMs: number;
  runs: VersusRun[];
}

declare global {
  interface Window {
    __versus?: VersusReport;
    __error?: string;
  }
}

/** Generates newTokens tokens greedily after prompt, calling onToken with each id as it is known. */
type Generate = (prompt: number[], newTokens: number, onToken: (id: number) => void) => Promise<void>;

const status = document.querySelector<HTMLParagraphElement>("#status")!;
const query = new URLSearchParams(location.search);

async function ours(): Promise<{ adapter: string; versions: Record<string, string>; generate: Generate }> {
  const { device, report } = await requestGpu();
  device.addEventListener("uncapturederror", (event) => {
    window.__error = event.error.message;
  });
  const precision = (query.get("precision") ?? "fp32") as Precision;
  if (!PRECISIONS.includes(precision)) throw new Error("Unknown precision " + precision);
  const options: EngineOptions = query.get("config") === "naive" ? BASELINE_OPTIONS : { matmul: "blocked", matvec: "split", others: "fast", logits: "last", kvCache: true, precision };
  const engine = await Engine.create(device, await loadModel(device), options);
  const speculate = query.get("speculate") === "1";
  return {
    adapter: report.adapter.vendor + " / " + report.adapter.architecture + (report.adapter.isFallbackAdapter ? " (SOFTWARE FALLBACK)" : ""),
    versions: {},
    generate: async (prompt, newTokens, onToken) => {
      const speculation = speculate ? { drafter: new NgramDrafter(), settings: SPECULATION_DEFAULTS } : undefined;
      for await (const token of generate(engine, prompt, { temperature: 0, topK: 0, seed: 0, stopAtEndOfText: false, maxNewTokens: newTokens, speculation })) onToken(token.id);
    },
  };
}

// transformers.js is not a dependency of this project: pnpm versus:setup puts its published
// build, the ONNX Runtime files it loads, and the ONNX models under engines/.
async function transformersJs(): Promise<{ adapter: string; versions: Record<string, string>; generate: Generate }> {
  const base = location.origin + "/engines/transformers.js/";
  const tf: any = await import(/* @vite-ignore */ base + "package/dist/transformers.js");
  tf.env.allowRemoteModels = false;
  tf.env.allowLocalModels = true;
  tf.env.localModelPath = base + "models/";
  tf.env.useBrowserCache = false;
  tf.env.backends.onnx.wasm.wasmPaths = { mjs: base + "ort/ort-wasm-simd-threaded.asyncify.mjs", wasm: base + "ort/ort-wasm-simd-threaded.asyncify.wasm" };
  if (query.has("threads")) tf.env.backends.onnx.wasm.numThreads = Number(query.get("threads"));
  const device = query.get("device") ?? "webgpu";
  const model = await tf.AutoModelForCausalLM.from_pretrained("onnx-community/gpt2-ONNX", { device, dtype: query.get("dtype") ?? "fp32" });
  const info = device === "webgpu" ? (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }))?.info : undefined;
  return {
    adapter: info ? info.vendor + " / " + info.architecture : "none (WASM, " + (tf.env.backends.onnx.wasm.numThreads ?? "default") + " threads)",
    versions: { "transformers.js": tf.env.version, "onnxruntime-web": tf.env.backends.onnx.versions?.web ?? "?" },
    generate: async (prompt, newTokens, onToken) => {
      // A streamer is shown the prompt first and then every new token as it is chosen.
      let sawPrompt = false;
      const streamer = new (class extends tf.BaseStreamer {
        put(value: bigint[][]) {
          if (sawPrompt) for (const id of value[0]) onToken(Number(id));
          sawPrompt = true;
        }
        end() {}
      })();
      const shape = [1, prompt.length];
      await model.generate({
        input_ids: new tf.Tensor("int64", BigInt64Array.from(prompt, BigInt), shape),
        attention_mask: new tf.Tensor("int64", new BigInt64Array(prompt.length).fill(1n), shape),
        max_new_tokens: newTokens,
        min_new_tokens: newTokens,
        do_sample: false,
        streamer,
      });
    },
  };
}

async function run(): Promise<VersusReport> {
  const prompts: { name: string; ids: number[]; newTokens: number }[] = (await (await fetch("/docs/comparison/workload.json")).json()).prompts;
  status.textContent = "Loading the model…";
  const loading = performance.now();
  const engine = await (query.get("engine") === "transformers.js" ? transformersJs() : ours());
  const loadMs = performance.now() - loading;
  const once = async (prompt: (typeof prompts)[number]): Promise<VersusRun> => {
    const ids: number[] = [];
    const tokenMs: number[] = [];
    const start = performance.now();
    await engine.generate(prompt.ids, prompt.newTokens, (id) => {
      ids.push(id);
      tokenMs.push(performance.now() - start);
    });
    if (ids.length !== prompt.newTokens) throw new Error("Asked for " + prompt.newTokens + " tokens after the " + prompt.name + " prompt and got " + ids.length);
    return { prompt: prompt.name, ids, tokenMs };
  };
  // Untimed: the first pass at each shape pays for shader compilation and allocation.
  for (const prompt of prompts) {
    status.textContent = "Warming up on the " + prompt.name + " prompt…";
    await once(prompt);
  }
  const runs: VersusRun[] = [];
  const count = Number(query.get("runs") ?? 2);
  for (let r = 0; r < count; r++) {
    for (const prompt of prompts) {
      status.textContent = "Run " + (r + 1) + " of " + count + ", " + prompt.name + " prompt…";
      runs.push(await once(prompt));
    }
  }
  const chrome = (await (navigator as unknown as { userAgentData?: { getHighEntropyValues(hints: string[]): Promise<{ uaFullVersion?: string }> } }).userAgentData?.getHighEntropyValues(["uaFullVersion"]))?.uaFullVersion;
  return { userAgent: navigator.userAgent, adapter: engine.adapter, versions: { ...engine.versions, chrome: chrome ?? "?" }, crossOriginIsolated, loadMs, runs };
}

run().then(
  (report) => {
    status.textContent = "Done.";
    document.querySelector("#out")!.textContent = report.runs.map((r) => r.prompt.padEnd(6) + " first token " + r.tokenMs[0].toFixed(1) + " ms, then " + ((r.ids.length - 1) / ((r.tokenMs.at(-1)! - r.tokenMs[0]) / 1000)).toFixed(1) + " tokens/sec").join("\n");
    window.__versus = report;
  },
  (error: unknown) => {
    status.textContent = "Failed: " + String(error);
    window.__error = String(error instanceof Error ? (error.stack ?? error.message) : error);
  },
);
