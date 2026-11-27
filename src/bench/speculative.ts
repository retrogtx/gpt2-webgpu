// Stage 5 measurements: what a cached pass over a few rows costs, and what speculative
// decoding does to generation speed on several kinds of text.
import { BASELINE_OPTIONS, type Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
import { argmax } from "../engine/sample.ts";
import { NGRAM_DEFAULTS, NgramDrafter, replay, SPECULATION_DEFAULTS, type NgramDrafterOptions, type SpeculationSettings } from "../engine/speculate.ts";
import type { GpuReport } from "../gpu/device.ts";
import { PRECISIONS, type Precision } from "../model/quantize.ts";
import { decode, encode } from "../tokenizer.ts";
import { WORKLOADS } from "./workloads.ts";

const EVERYTHING: EngineOptions = { ...BASELINE_OPTIONS, matmul: "blocked", matvec: "split", others: "fast", logits: "last", kvCache: true };

const precisions = (query: URLSearchParams, fallback: string): Precision[] =>
  (query.get("precisions") ?? fallback).split(",").map((name) => {
    if (!PRECISIONS.includes(name as Precision)) throw new Error("Unknown precision " + name);
    return name as Precision;
  });

/** ?mode=passes: the time of one cached pass over a few rows, by how it is computed. */
export interface PassesBench {
  mode: "passes";
  gpu: GpuReport;
  rows: number[];
  cacheLengths: number[];
  reps: number;
  configs: {
    /**
     * "verify": every row through the one-row kernels with logits for every row read back,
     * the pass speculative decoding runs. "many-<kernel>": the many-row kernels with that
     * matmul, logits computed for every row and the last row's read back, which is what a
     * verify pass that did not have to match one-token steps bit for bit could cost.
     */
    name: string;
    precision: Precision;
    options: EngineOptions;
    cells: { cacheLength: number; rows: number; ms: number[]; encodeMs: number[]; profile: { name: string; ns: number }[] }[];
  }[];
}

export async function passesBench(engine: Engine, gpu: GpuReport, query: URLSearchParams, say: (text: string) => void): Promise<PassesBench> {
  const rows = (query.get("rows") ?? "1,2,3,5,9,17").split(",").map(Number);
  const cacheLengths = (query.get("lengths") ?? "128,768").split(",").map(Number);
  const reps = Number(query.get("reps") ?? 15);
  const text = encode(" Hello, I'm a language model,".repeat(Math.ceil((Math.max(...cacheLengths) + Math.max(...rows)) / 8) + 1));
  const configs: PassesBench["configs"] = [];
  for (const precision of precisions(query, "fp32,fp16")) {
    configs.push({ name: "verify", precision, options: { ...EVERYTHING, precision }, cells: [] });
    for (const matmul of Object.keys(MATMUL_KERNELS) as MatmulName[]) {
      // The naive kernel is far slower, and split-transposed is split with another weight layout.
      if (matmul === "naive" || matmul === "split-transposed" || (precision !== "fp32" && matmul === "tiled")) continue;
      configs.push({ name: "many-" + matmul, precision, options: { ...EVERYTHING, logits: "all", matmul, precision }, cells: [] });
    }
  }
  const canProfile = engine.device.features.has("timestamp-query");
  for (const config of configs) {
    await engine.setOptions(config.options);
    const run = { everyRow: config.name === "verify" };
    for (const cacheLength of cacheLengths) {
      engine.reset();
      await engine.extend(text.slice(0, cacheLength));
      for (const count of rows) {
        say("Pass cost, " + config.precision + " " + config.name + ": " + count + " rows after " + cacheLength + " cached");
        const tokens = text.slice(cacheLength, cacheLength + count);
        const cell: PassesBench["configs"][number]["cells"][number] = { cacheLength, rows: count, ms: [], encodeMs: [], profile: [] };
        for (let r = -3; r < reps; r++) {
          const start = performance.now();
          const result = await engine.extend(tokens, run);
          // What the loop does with the logits: one choice per row it was given.
          let chosen = 0;
          for (const logits of result.rowLogits ?? [result.logits]) chosen += argmax(logits);
          const ms = performance.now() - start;
          engine.rollback(cacheLength);
          if (r < 0 || chosen < 0) continue;
          cell.ms.push(ms);
          cell.encodeMs.push(result.cpu.encodeMs);
        }
        if (canProfile) {
          cell.profile = (await engine.extend(tokens, { ...run, profile: true })).profile!;
          engine.rollback(cacheLength);
        }
        config.cells.push(cell);
      }
    }
  }
  return { mode: "passes", gpu, rows, cacheLengths, reps, configs };
}

/** ?mode=speculate: generation with speculative decoding off and on, on each workload. */
export interface SpeculateBench {
  mode: "speculate";
  gpu: GpuReport;
  /** Tokens kept when the context fills, if the runs are allowed to outgrow it. */
  slideTo: number | null;
  tokens: number;
  runs: number;
  settings: SpeculationSettings;
  drafter: NgramDrafterOptions;
  results: {
    workload: string;
    kind: string;
    about: string;
    precision: Precision;
    promptTokens: number;
    sampling: { temperature: number; topK: number; seed: number };
    /** The prompt's tokens followed by the generated ones. */
    ids: number[];
    text: string;
    /** Every run, with drafting off and on, produced the same tokens. */
    identical: boolean;
    /** The passes of the runs with drafting on are the ones replaying the tokens predicts. Not checked (null) when the context slid. */
    replayMatches: boolean | null;
    /** Per run. Prefill is the pass over the prompt and any pass that refilled the cache after the context slid; decode is every other token. */
    off: { prefillMs: number; decodeMs: number }[];
    on: { prefillMs: number; decodeMs: number; passes: { rows: number; drafted: number; accepted: number; ms: number }[] }[];
  }[];
}

export async function speculateBench(engine: Engine, gpu: GpuReport, query: URLSearchParams, say: (text: string) => void): Promise<SpeculateBench> {
  const tokens = Number(query.get("tokens") ?? 256);
  const runs = Number(query.get("runs") ?? 3);
  const number = (name: string, fallback: number) => Number(query.get(name) ?? fallback);
  const settings: SpeculationSettings = {
    enabled: true,
    maxDraft: number("maxDraft", SPECULATION_DEFAULTS.maxDraft),
    minDraft: number("minDraft", SPECULATION_DEFAULTS.minDraft),
    policy: query.get("policy") === "fixed" ? "fixed" : query.get("policy") === "adaptive" ? "adaptive" : SPECULATION_DEFAULTS.policy,
  };
  const drafter: NgramDrafterOptions = { minMatch: number("minMatch", NGRAM_DEFAULTS.minMatch), maxMatch: number("maxMatch", NGRAM_DEFAULTS.maxMatch), candidates: number("candidates", NGRAM_DEFAULTS.candidates) };
  const wanted = query.get("workloads")?.split(",");
  // For runs longer than the model's context: keep this many recent tokens when it fills, as the demo page does.
  const slideTo = query.has("slide") ? Number(query.get("slide")) : undefined;
  const temperature = query.has("temperature") ? Number(query.get("temperature")) : undefined;
  const results: SpeculateBench["results"] = [];
  for (const precision of precisions(query, "fp32")) {
    await engine.setOptions({ ...EVERYTHING, precision });
    for (const workload of WORKLOADS) {
      if (wanted && !wanted.includes(workload.name)) continue;
      const prompt = encode(workload.prompt);
      const sampling = { temperature: temperature !== undefined && workload.temperature > 0 ? temperature : workload.temperature, topK: workload.topK, seed: workload.seed };
      const once = async (speculate: boolean) => {
        const ids: number[] = [];
        const passes: SpeculateBench["results"][number]["on"][number]["passes"] = [];
        let prefillMs = 0;
        let decodeMs = 0;
        const speculation = speculate ? { drafter: new NgramDrafter(drafter), settings } : undefined;
        for await (const token of generate(engine, prompt, { ...sampling, maxNewTokens: tokens, stopAtEndOfText: false, speculation, slideTo })) {
          // A pass that refills the cache after the context slid is a prefill too, and the same with drafting off and on.
          if (token.phase === "prefill") prefillMs += token.ms;
          else decodeMs += token.ms;
          if (token.pass) passes.push({ ...token.pass, ms: token.ms });
          ids.push(token.id);
        }
        return { ids, prefillMs, decodeMs, passes };
      };
      // Untimed: shader compilation, and both kinds of pass.
      await once(false);
      await once(true);
      const result: SpeculateBench["results"][number] = { workload: workload.name, kind: workload.kind, about: workload.about, precision, promptTokens: prompt.length, sampling, ids: [], text: "", identical: true, replayMatches: true, off: [], on: [] };
      for (let r = 0; r < runs; r++) {
        say("Speculative decoding, " + precision + ", " + workload.name + ": run " + (r + 1) + "/" + runs);
        const off = await once(false);
        const on = await once(true);
        if (r === 0) {
          result.ids = [...prompt, ...off.ids];
          result.text = decode(off.ids);
        }
        const expected = result.ids.slice(prompt.length);
        if ([off.ids, on.ids].some((ids) => ids.length !== expected.length || ids.some((id, i) => id !== expected[i]))) result.identical = false;
        const predicted = replay(result.ids, prompt.length, settings, new NgramDrafter(drafter));
        if (slideTo !== undefined) result.replayMatches = null;
        else if (predicted.length !== on.passes.length || predicted.some((pass, i) => pass.rows !== on.passes[i].rows || pass.drafted !== on.passes[i].drafted || pass.accepted !== on.passes[i].accepted)) result.replayMatches = false;
        result.off.push({ prefillMs: off.prefillMs, decodeMs: off.decodeMs });
        result.on.push({ prefillMs: on.prefillMs, decodeMs: on.decodeMs, passes: on.passes });
      }
      results.push(result);
    }
  }
  return { mode: "speculate", gpu, slideTo: slideTo ?? null, tokens, runs, settings, drafter, results };
}
