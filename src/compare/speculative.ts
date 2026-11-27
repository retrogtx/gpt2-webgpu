// Checks that speculative decoding changes nothing but the number of passes.
import { BASELINE_OPTIONS, type Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, type MatmulName } from "../engine/matmul.ts";
import { NgramDrafter, SPECULATION_DEFAULTS, type SpeculationSettings } from "../engine/speculate.ts";
import type { Precision } from "../model/quantize.ts";
import { REFERENCE_URL } from "./reference.ts";

/** reference/speculative.json, written by python/dump_speculative.py. */
export interface SpeculativeReference {
  prompts: { name: string; text: string; token_ids: number[]; new_token_ids: number[]; top1_minus_top2: number[]; new_text: string }[];
}

export interface SpeculativeReport {
  /**
   * The guarantee the loop rests on: a row computed in a pass with other rows (everyRow) has
   * the same logits, bit for bit, as the same row computed in a pass of its own.
   */
  rows: { settings: string; cached: number; rows: number; values: number; different: number; maxAbsDiff: number }[];
  /** Greedy generation with drafting off and on, against PyTorch and against each other. */
  greedy: {
    prompt: string;
    settings: string;
    tokens: number;
    matchedTorchOff: number;
    matchedTorchOn: number;
    matchedOnOff: number;
    passes: number;
    drafted: number;
    accepted: number;
    /** Passes in which a draft token was rejected and the cache rolled back. */
    rejections: number;
    /** Tokens emitted after the first rejection, all of which have to be right as well. */
    tokensAfterFirstRejection: number;
  }[];
  /** Sampling with a fixed seed, drafting off against on. */
  sampled: { prompt: string; settings: string; tokens: number; matched: number; drafted: number; accepted: number; rejections: number }[];
  sampling: { temperature: number; topK: number; seed: number };
  /**
   * A seeded run long enough for the context to fill and slide, drafting off against on. A
   * pass that drafted across the point where the context fills would emit tokens that
   * generation without drafting only produces after sliding, from another context.
   */
  sliding: { prompt: string; settings: string; tokens: number; slideTo: number; slides: number; matched: number; drafted: number; accepted: number };
  pass: boolean;
}

const describe = (o: EngineOptions) => o.matmul + " / " + o.matvec + ", " + o.others + " layernorm and attention, " + o.precision;

export async function speculativeChecks(engine: Engine, longPrompt: number[], shortGreedy: { name: string; token_ids: number[]; new_token_ids: number[] }, say: (text: string) => void): Promise<SpeculativeReport> {
  const response = await fetch(REFERENCE_URL + "/speculative.json");
  if (!response.ok) throw new Error(REFERENCE_URL + "/speculative.json: HTTP " + response.status + ". Run pnpm reference.");
  const reference: SpeculativeReference = await response.json();
  const cachedNaive: EngineOptions = { ...BASELINE_OPTIONS, logits: "last", kvCache: true };
  const everyKernel: EngineOptions = { ...cachedNaive, matmul: "blocked", matvec: "split", others: "fast" };

  // Each one-row matmul kernel with the fast kernels, the naive kernels, and each precision.
  const rowSettings: EngineOptions[] = [
    ...(Object.keys(MATMUL_KERNELS) as MatmulName[]).map((matvec) => ({ ...everyKernel, matvec })),
    cachedNaive,
    { ...cachedNaive, matmul: "blocked" as const, matvec: "split" as const },
    ...(["fp16", "int8", "int8-mixed"] as Precision[]).map((precision) => ({ ...everyKernel, precision })),
  ];
  // Passes that start at these cache lengths with this many rows. The first and last cross a
  // multiple of 64 positions, where a kernel that slices a row by the pass's length and not
  // the row's own would group its sums differently.
  const cases = [
    { cached: 60, rows: 9 },
    { cached: 100, rows: 17 },
    { cached: 126, rows: 5 },
  ];
  const rows: SpeculativeReport["rows"] = [];
  for (const options of rowSettings) {
    say("Speculative decoding: rows of one pass against passes of their own, " + describe(options) + "…");
    await engine.setOptions(options);
    for (const { cached, rows: count } of cases) {
      engine.reset();
      await engine.extend(longPrompt.slice(0, cached));
      const together = (await engine.extend(longPrompt.slice(cached, cached + count), { everyRow: true })).rowLogits!;
      engine.rollback(cached);
      let different = 0;
      let maxAbsDiff = 0;
      for (let row = 0; row < count; row++) {
        const alone = (await engine.extend([longPrompt[cached + row]])).logits;
        for (let i = 0; i < alone.length; i++) {
          if (together[row][i] === alone[i]) continue;
          different++;
          maxAbsDiff = Math.max(maxAbsDiff, Math.abs(together[row][i] - alone[i]));
        }
      }
      rows.push({ settings: describe(options), cached, rows: count, values: count * together[0].length, different, maxAbsDiff });
    }
  }

  const settings: SpeculationSettings = { ...SPECULATION_DEFAULTS };
  const run = async (prompt: number[], tokens: number, sampling: { temperature: number; topK: number; seed: number }, speculate: boolean, slideTo?: number) => {
    const ids: number[] = [];
    let slides = 0;
    let passes = 0;
    let drafted = 0;
    let accepted = 0;
    let rejections = 0;
    let firstRejectionAt = -1;
    const speculation = speculate ? { drafter: new NgramDrafter(), settings } : undefined;
    for await (const token of generate(engine, prompt, { ...sampling, maxNewTokens: tokens, stopAtEndOfText: false, speculation, slideTo })) {
      if (token.phase === "prefill" && ids.length > 0) slides++;
      if (token.pass) {
        passes++;
        drafted += token.pass.drafted;
        accepted += token.pass.accepted;
        if (token.pass.accepted < token.pass.drafted) {
          rejections++;
          if (firstRejectionAt === -1) firstRejectionAt = ids.length;
        }
      }
      ids.push(token.id);
    }
    return { ids, passes, drafted, accepted, rejections, slides, tokensAfterFirstRejection: firstRejectionAt === -1 ? 0 : ids.length - firstRejectionAt };
  };
  const sameUntil = (a: number[], b: number[]) => {
    const first = a.findIndex((id, i) => id !== b[i]);
    return first === -1 ? Math.min(a.length, b.length) : first;
  };

  const greedy: SpeculativeReport["greedy"] = [];
  const greedySampling = { temperature: 0, topK: 0, seed: 0 };
  const greedyPrompts = [shortGreedy, ...reference.prompts];
  for (const options of [everyKernel, cachedNaive]) {
    await engine.setOptions(options);
    for (const prompt of greedyPrompts) {
      say("Speculative decoding: greedy, drafting off and on, " + prompt.name + ", " + describe(options) + "…");
      const expected = prompt.new_token_ids;
      const off = await run(prompt.token_ids, expected.length, greedySampling, false);
      const on = await run(prompt.token_ids, expected.length, greedySampling, true);
      greedy.push({
        prompt: prompt.name,
        settings: describe(options),
        tokens: expected.length,
        matchedTorchOff: sameUntil(off.ids, expected),
        matchedTorchOn: sameUntil(on.ids, expected),
        matchedOnOff: on.ids.length === off.ids.length ? sameUntil(on.ids, off.ids) : 0,
        passes: on.passes,
        drafted: on.drafted,
        accepted: on.accepted,
        rejections: on.rejections,
        tokensAfterFirstRejection: on.tokensAfterFirstRejection,
      });
    }
  }

  const sampling = { temperature: 0.8, topK: 40, seed: 1 };
  const sampled: SpeculativeReport["sampled"] = [];
  for (const options of [everyKernel, ...(["fp16", "int8", "int8-mixed"] as Precision[]).map((precision) => ({ ...everyKernel, precision }))]) {
    await engine.setOptions(options);
    for (const prompt of reference.prompts) {
      say("Speculative decoding: seeded sampling, drafting off and on, " + prompt.name + ", " + describe(options) + "…");
      const tokens = 160;
      const off = await run(prompt.token_ids, tokens, sampling, false);
      const on = await run(prompt.token_ids, tokens, sampling, true);
      sampled.push({ prompt: prompt.name, settings: describe(options), tokens, matched: on.ids.length === off.ids.length ? sameUntil(on.ids, off.ids) : 0, drafted: on.drafted, accepted: on.accepted, rejections: on.rejections });
    }
  }

  say("Speculative decoding: a seeded run past the end of the context, drafting off and on…");
  await engine.setOptions(everyKernel);
  const long = reference.prompts.find((p) => p.name === "code")!;
  const slidingTokens = 2200;
  const slideTo = 256;
  const slidOff = await run(long.token_ids, slidingTokens, sampling, false, slideTo);
  const slidOn = await run(long.token_ids, slidingTokens, sampling, true, slideTo);
  const sliding: SpeculativeReport["sliding"] = { prompt: long.name, settings: describe(everyKernel), tokens: slidingTokens, slideTo, slides: slidOn.slides, matched: slidOn.ids.length === slidOff.ids.length ? sameUntil(slidOn.ids, slidOff.ids) : 0, drafted: slidOn.drafted, accepted: slidOn.accepted };

  return {
    rows,
    greedy,
    sampled,
    sampling,
    sliding,
    pass:
      sliding.matched === sliding.tokens &&
      sliding.slides >= 2 &&
      sliding.accepted > 0 &&
      rows.every((r) => r.different === 0) &&
      greedy.every((g) => g.matchedTorchOff === g.tokens && g.matchedTorchOn === g.tokens && g.matchedOnOff === g.tokens) &&
      // The checks mean something only if drafts were both accepted and rejected, and text went on after a rollback.
      greedy.some((g) => g.accepted > 0 && g.rejections > 0 && g.tokensAfterFirstRejection > 1) &&
      sampled.every((s) => s.matched === s.tokens) &&
      sampled.some((s) => s.accepted > 0 && s.rejections > 0),
  };
}
