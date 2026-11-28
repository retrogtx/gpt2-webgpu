// GPT-2 small on this engine and on others, on the same two prompts, with every run saved.
//   pnpm versus                          every configuration, 5 rounds of 2 runs -> docs/comparison/results.json
//   pnpm versus --engine llama.cpp       one engine: ours, transformers.js, llama.cpp, pytorch, mlx
//   pnpm versus --only metal             configurations whose name contains this
//   pnpm versus --rounds 1 --runs 1 --out bench-results/versus-try.json
//   pnpm versus --threads 4              CPU threads for llama.cpp, PyTorch, and WASM; default: each engine's own choice
//   pnpm versus --llama "-ub 512"        extra llama-server flags
//   pnpm versus --ignore "Terminal"      a process the quiet check should overlook, as a regular expression on its name
//   pnpm versus --any-conditions         measure even on battery or on a busy machine
// pnpm versus:setup fetches what the other engines need into engines/; pnpm versus:chart
// draws the chart and prints the table of docs/comparison.md.
//
// In every round each configuration gets a process of its own: it loads the model, generates
// from each prompt once untimed, then --runs times with the clock running. A round goes
// through the configurations in order, so slow drift in the machine falls on all alike.
// Every engine is handed token ids and decodes greedily with its KV cache. A run's clock
// starts when the engine is handed the ids and is read as each new token id comes back.
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { loadavg } from "node:os";
import { dirname, join } from "node:path";
import type { VersusReport } from "../src/pages/versus.ts";
import { pageResult, root, withPage } from "./chrome.ts";

export interface SavedRun {
  config: string;
  round: number;
  prompt: string;
  /** When each new token arrived, in milliseconds since the engine was handed the prompt. */
  tokenMs: number[];
  /** How many leading tokens equal PyTorch's greedy continuation. */
  same: number;
  /** The engine's own account of the same run, where it gives one. */
  own?: Record<string, number>;
  /** The machine just before this configuration started. */
  before: Conditions;
}

export interface SavedConfig {
  engine: string;
  name: string;
  label: string;
  /** Where the arithmetic runs. */
  where: string;
  precision: string;
  settings: string;
  versions?: Record<string, string>;
  detail?: Record<string, unknown>;
  /** The new tokens of the first run that differed from PyTorch's, per prompt. */
  differing?: Record<string, number[]>;
}

export interface VersusResults {
  started: string;
  finished: string;
  machine: string;
  rounds: number;
  runsPerRound: number;
  prompts: { name: string; about: string; promptTokens: number; newTokens: number }[];
  configs: SavedConfig[];
  runs: SavedRun[];
}

interface Conditions {
  power: string;
  lowPowerMode: boolean;
  /** Percent of all CPU cores idle over one second. */
  idle: number;
  load: number;
}

interface Outcome {
  versions: Record<string, string>;
  detail?: Record<string, unknown>;
  runs: { prompt: string; ids: number[]; tokenMs: number[]; own?: Record<string, number> }[];
}

interface Config extends SavedConfig {
  run(runs: number): Promise<Outcome>;
}

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const rounds = Number(arg("rounds", "5"));
const runsPerRound = Number(arg("runs", "2"));
const out = join(root, arg("out", "docs/comparison/results.json"));
const anyConditions = process.argv.includes("--any-conditions");
const threads = process.argv.includes("--threads") ? arg("threads", "") : undefined;
const workload: { prompts: { name: string; about: string; ids: number[]; newTokens: number; expected: number[] }[] } = JSON.parse(readFileSync(join(root, "docs", "comparison", "workload.json"), "utf8"));
const engines = join(root, "engines");
const sh = (command: string, args: string[]) => execFileSync(command, args, { encoding: "utf8" });
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

// Cross-origin isolation gives the page WASM threads and a finer clock.
const ISOLATED = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

function browser(query: string): Config["run"] {
  return async (runs) => {
    const report = await withPage("versus.html?" + query + "&runs=" + runs + (threads ? "&threads=" + threads : ""), (page) => pageResult<VersusReport>(page, "__versus", 1_800_000), { headers: ISOLATED });
    if (report.adapter.includes("SOFTWARE")) throw new Error("Chrome gave a software adapter: " + report.adapter);
    return { versions: report.versions, detail: { adapter: report.adapter, crossOriginIsolated: report.crossOriginIsolated, loadMs: Math.round(report.loadMs) }, runs: report.runs };
  };
}

const LLAMA = join(engines, "llama.cpp");
function llama(file: string, flags: string[]): Config["run"] {
  return async (runs) => {
    const port = 18400 + Math.floor(Math.random() * 500);
    const binary = join(LLAMA, "bin", "llama-server");
    const server = spawn(binary, ["-m", join(LLAMA, file), "-c", "1024", "-b", "2048", "-ub", "2048", "--parallel", "1", "--no-webui", "--port", String(port), ...flags, ...(threads ? ["-t", threads] : []), ...arg("llama", "").split(" ").filter(Boolean)], { stdio: ["ignore", "ignore", "pipe"] });
    let log = "";
    server.stderr.on("data", (chunk: Buffer) => (log += chunk.toString()));
    try {
      for (let i = 0; ; i++) {
        if (server.exitCode !== null || i > 240) throw new Error("llama-server did not start:\n" + log.slice(-2000));
        if (await fetch("http://127.0.0.1:" + port + "/health").then((r) => r.ok, () => false)) break;
        await sleep(250);
      }
      const once = async (prompt: (typeof workload.prompts)[number]) => {
        const ids: number[] = [];
        const tokenMs: number[] = [];
        let timings: Record<string, number> | undefined;
        const start = performance.now();
        const response = await fetch("http://127.0.0.1:" + port + "/completion", { method: "POST", body: JSON.stringify({ prompt: prompt.ids, n_predict: prompt.newTokens, temperature: 0, cache_prompt: false, ignore_eos: true, return_tokens: true, stream: true }) });
        let buffer = "";
        const decoder = new TextDecoder();
        for await (const chunk of response.body!) {
          const now = performance.now() - start;
          buffer += decoder.decode(chunk, { stream: true });
          for (let end = buffer.indexOf("\n\n"); end !== -1; end = buffer.indexOf("\n\n")) {
            const event = buffer.slice(0, end);
            buffer = buffer.slice(end + 2);
            if (!event.startsWith("data: ")) continue;
            const data = JSON.parse(event.slice(6));
            if (data.error) throw new Error("llama-server: " + JSON.stringify(data.error));
            for (const id of data.tokens ?? []) {
              ids.push(id);
              tokenMs.push(now);
            }
            if (data.stop) timings = data.timings;
          }
        }
        if (!timings || timings.prompt_n !== prompt.ids.length) throw new Error("llama-server evaluated " + timings?.prompt_n + " prompt tokens of " + prompt.ids.length);
        return { prompt: prompt.name, ids, tokenMs, own: { promptMs: timings.prompt_ms, predictedMs: timings.predicted_ms, predictedTokens: timings.predicted_n } };
      };
      for (const prompt of workload.prompts) await once(prompt);
      const measured: Outcome["runs"] = [];
      for (let r = 0; r < runs; r++) for (const prompt of workload.prompts) measured.push(await once(prompt));
      const used = /n_threads = (\d+)/.exec(log)?.[1];
      const version = spawnSync(binary, ["--version"], { encoding: "utf8" });
      return { versions: { "llama.cpp": /version: (.+)/.exec(version.stdout + version.stderr)?.[1] ?? "?" }, detail: { threads: used ? Number(used) : null }, runs: measured };
    } finally {
      server.kill();
      await new Promise((resolve) => server.once("exit", resolve));
    }
  };
}

function python(script: string, args: string[], extra: string[] = []): Config["run"] {
  return async (runs) => {
    const output = execFileSync("uv", ["run", "-q", ...extra, script, ...args, "--runs", String(runs), ...(threads && args.includes("cpu") ? ["--threads", threads] : [])], { cwd: join(root, "python"), encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 26 });
    const report = JSON.parse(output.split("\n").findLast((line) => line.startsWith("{"))!);
    return { versions: report.versions, detail: { threads: report.threads, loadMs: report.loadMs }, runs: report.runs };
  };
}

const MLX = ["--with", "mlx-lm==0.32.2", "--with", "mlx==0.32.5"];
const FAST = "KV cache, blocked matmul for the prompt, split matmul per token, fast layernorm and attention";
const TJS = "transformers.js model.generate() on ONNX Runtime Web, onnx-community/gpt2-ONNX";
const CONFIGS: Config[] = [
  { engine: "ours", name: "ours-naive", label: "This engine, naive baseline", where: "browser, WebGPU", precision: "fp32", settings: "no KV cache, naive kernels, logits for every position", run: browser("engine=ours&config=naive") },
  { engine: "ours", name: "ours-fp32", label: "This engine", where: "browser, WebGPU", precision: "fp32", settings: FAST, run: browser("engine=ours&config=fast&precision=fp32") },
  { engine: "ours", name: "ours-fp16", label: "This engine", where: "browser, WebGPU", precision: "fp16", settings: FAST, run: browser("engine=ours&config=fast&precision=fp16") },
  { engine: "ours", name: "ours-int8-mixed", label: "This engine", where: "browser, WebGPU", precision: "int8-mixed", settings: FAST + "; int8 matrices with a scale per row, fp16 token table", run: browser("engine=ours&config=fast&precision=int8-mixed") },
  { engine: "ours", name: "ours-fp32-speculative", label: "This engine, speculative decoding", where: "browser, WebGPU", precision: "fp32", settings: FAST + "; drafts copied from the text so far and checked in one pass", run: browser("engine=ours&config=fast&precision=fp32&speculate=1") },
  { engine: "transformers.js", name: "tjs-webgpu-fp32", label: "transformers.js", where: "browser, WebGPU", precision: "fp32", settings: TJS + " model.onnx", run: browser("engine=transformers.js&device=webgpu&dtype=fp32") },
  { engine: "transformers.js", name: "tjs-webgpu-fp16", label: "transformers.js", where: "browser, WebGPU", precision: "fp16", settings: TJS + " model_fp16.onnx", run: browser("engine=transformers.js&device=webgpu&dtype=fp16") },
  { engine: "transformers.js", name: "tjs-wasm-fp32", label: "transformers.js", where: "browser, WASM on the CPU", precision: "fp32", settings: TJS + " model.onnx", run: browser("engine=transformers.js&device=wasm&dtype=fp32") },
  { engine: "transformers.js", name: "tjs-wasm-q8", label: "transformers.js", where: "browser, WASM on the CPU", precision: "8-bit", settings: TJS + " model_quantized.onnx", run: browser("engine=transformers.js&device=wasm&dtype=q8") },
  ...["f32", "f16", "q8_0"].flatMap((type): Config[] => [
    { engine: "llama.cpp", name: "llama-metal-" + type, label: "llama.cpp", where: "native, Metal", precision: type.toUpperCase(), settings: "llama-server -ngl 99, one batch per prompt", run: llama("gpt2-" + type + ".gguf", ["-ngl", "99"]) },
    { engine: "llama.cpp", name: "llama-cpu-" + type, label: "llama.cpp", where: "native, CPU", precision: type.toUpperCase(), settings: "llama-server --device none -ngl 0, one batch per prompt", run: llama("gpt2-" + type + ".gguf", ["--device", "none", "-ngl", "0"]) },
  ]),
  { engine: "pytorch", name: "torch-mps-fp32", label: "PyTorch", where: "native, Metal (MPS)", precision: "fp32", settings: "a loop over GPT2LMHeadModel with its KV cache, inference mode", run: python("versus_torch.py", ["--device", "mps"]) },
  { engine: "pytorch", name: "torch-mps-fp16", label: "PyTorch", where: "native, Metal (MPS)", precision: "fp16", settings: "a loop over GPT2LMHeadModel with its KV cache, inference mode", run: python("versus_torch.py", ["--device", "mps", "--dtype", "fp16"]) },
  { engine: "pytorch", name: "torch-cpu-fp32", label: "PyTorch", where: "native, CPU", precision: "fp32", settings: "a loop over GPT2LMHeadModel with its KV cache, inference mode", run: python("versus_torch.py", ["--device", "cpu"]) },
  ...["fp32", "fp16"].map((dtype): Config => ({ engine: "mlx", name: "mlx-" + dtype, label: "MLX", where: "native, Metal", precision: dtype, settings: "a loop over mlx-lm's GPT-2 with its KV cache", run: python("versus_mlx.py", ["--dtype", dtype], MLX) })),
];

function conditions(): Conditions {
  const power = /'(.+?)'/.exec(sh("pmset", ["-g", "batt"]))?.[1] ?? "unknown";
  const lowPowerMode = /^\s*(?:low)?powermode\s+1/m.test(sh("pmset", ["-g"]));
  // The first sample of top covers the time since boot; the second covers the last second.
  const idle = Number(/([\d.]+)% idle/.exec(sh("top", ["-l", "2", "-n", "0", "-s", "1"]).split("CPU usage").at(-1)!)![1]);
  return { power, lowPowerMode, idle, load: loadavg()[0] };
}

// The window server is always drawing; --ignore names anything else that has to stay open.
const exempt = new RegExp("^(WindowServer|node|ps|top" + (process.argv.includes("--ignore") ? "|" + arg("ignore", "") : "") + ")");

/** Other processes that have been using more than half a core. ps reports a recent average, so this also catches a job that ran during a measurement and has just ended. */
function intruders(): string[] {
  return sh("ps", ["-Aro", "pcpu=,comm="])
    .split("\n")
    .map((row) => ({ cpu: parseFloat(row), name: row.trim().replace(/^[\d.]+\s+/, "").split("/").at(-1)! }))
    .filter((p) => p.cpu >= 50 && !exempt.test(p.name))
    .map((p) => p.name + " " + p.cpu.toFixed(0) + "%");
}

// The machine has to be on AC power with Low Power Mode off, and quiet: at least 80% of all
// cores free over a second, and no other process using more than half a core.
async function quiet(): Promise<Conditions> {
  for (let tries = 0; ; tries++) {
    const now = conditions();
    if (anyConditions) return now;
    if (now.power !== "AC Power" || now.lowPowerMode) throw new Error("Not measuring on " + now.power + (now.lowPowerMode ? " in Low Power Mode" : "") + ". Plug in and turn Low Power Mode off, or pass --any-conditions.");
    const others = intruders();
    if (now.idle >= 80 && !others.length) return now;
    if (tries === 360) throw new Error("The machine stayed busy (" + now.idle.toFixed(0) + "% idle" + (others.length ? ", " + others.join(", ") : "") + "). Close what is running, or pass --any-conditions.");
    if (tries % 6 === 0) console.error("  waiting for the machine to be quiet (" + now.idle.toFixed(0) + "% idle" + (others.length ? ", " + others.join(", ") : "") + ")");
    await sleep(5000);
  }
}

const wanted = CONFIGS.filter((c) => (!process.argv.includes("--engine") || c.engine === arg("engine", "")) && c.name.includes(arg("only", "")));
if (!wanted.length) throw new Error("No configuration matches. Engines: " + [...new Set(CONFIGS.map((c) => c.engine))].join(", "));
const field = (section: string, name: string) => new RegExp(name + ": (.+)").exec(sh("system_profiler", [section]))?.[1] ?? "?";
const results: VersusResults = {
  started: new Date().toISOString(),
  finished: "",
  machine: field("SPHardwareDataType", "Model Name") + ", " + field("SPHardwareDataType", "Chip") + ", " + field("SPHardwareDataType", "Total Number of Cores") + " CPU cores, " + field("SPDisplaysDataType", "Total Number of Cores") + " GPU cores, " + field("SPHardwareDataType", "Memory") + ", macOS " + sh("sw_vers", ["-productVersion"]).trim(),
  rounds,
  runsPerRound,
  prompts: workload.prompts.map((p) => ({ name: p.name, about: p.about, promptTokens: p.ids.length, newTokens: p.newTokens })),
  configs: wanted.map(({ run: _, ...saved }) => saved),
  runs: [],
};
const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
console.log(results.machine);
for (let round = 1; round <= rounds; round++) {
  for (const config of wanted) {
    let before = await quiet();
    let outcome = await config.run(runsPerRound);
    // A job that started while the configuration ran spoils it: wait and run it again.
    for (let others = intruders(); others.length && !anyConditions; others = intruders()) {
      console.error("  " + config.name + " again: " + others.join(", ") + " was running");
      before = await quiet();
      outcome = await config.run(runsPerRound);
    }
    const saved = results.configs.find((c) => c.name === config.name)!;
    saved.versions = outcome.versions;
    saved.detail = outcome.detail;
    for (const run of outcome.runs) {
      const expected = workload.prompts.find((p) => p.name === run.prompt)!.expected;
      if (run.ids.length !== expected.length) throw new Error(config.name + " returned " + run.ids.length + " tokens for the " + run.prompt + " prompt");
      const differs = run.ids.findIndex((id, i) => id !== expected[i]);
      const same = differs === -1 ? expected.length : differs;
      if (differs !== -1) (saved.differing ??= {})[run.prompt] ??= run.ids;
      results.runs.push({ config: config.name, round, prompt: run.prompt, tokenMs: run.tokenMs.map((ms) => Math.round(ms * 1000) / 1000), same, own: run.own, before });
    }
    const line = workload.prompts.map((p) => {
      const mine = outcome.runs.filter((r) => r.prompt === p.name);
      const same = Math.min(...results.runs.filter((r) => r.config === config.name && r.round === round && r.prompt === p.name).map((r) => r.same));
      return p.name + ": first token " + median(mine.map((r) => r.tokenMs[0])).toFixed(1) + " ms, then " + median(mine.map((r) => (r.ids.length - 1) / ((r.tokenMs.at(-1)! - r.tokenMs[0]) / 1000))).toFixed(1) + " tokens/sec, " + (same === p.newTokens ? "same tokens as PyTorch" : "SAME AS PYTORCH FOR ONLY " + same + " OF " + p.newTokens);
    });
    console.log("round " + round + "  " + config.name.padEnd(24) + line.join("  |  ") + "  (" + before.idle.toFixed(0) + "% idle before)");
    results.finished = new Date().toISOString();
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, JSON.stringify(results) + "\n");
  }
}
console.log("Wrote " + out);
