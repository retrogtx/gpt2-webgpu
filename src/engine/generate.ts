import { END_OF_TEXT } from "../tokenizer.ts";
import type { Engine, EngineOptions } from "./engine.ts";
import { sample, seededRandom, type SamplingOptions } from "./sample.ts";

export interface GenerateOptions extends SamplingOptions {
  maxNewTokens: number;
  seed: number;
  stopAtEndOfText: boolean;
  signal?: AbortSignal;
  /**
   * What to do when the sequence fills the model's context. Unset: stop. A number: keep that
   * many of the most recent tokens, drop the rest, and go on. GPT-2's positions are absolute,
   * so the kept tokens are processed again from position 0.
   */
  slideTo?: number;
  /**
   * Time every kernel of one decode pass in this many with GPU timestamp queries, starting
   * with the first decode pass after the engine's options change.
   */
  profileEvery?: number;
}

export interface GeneratedToken {
  id: number;
  /** Length of the sequence this token was predicted from. */
  seqLen: number;
  /**
   * Wall-clock milliseconds for this token: from starting the pass to holding the sampled
   * id, so it includes the GPU work, the logits readback, and sampling.
   */
  ms: number;
  /**
   * "prefill" for the first token, whose pass processes the whole prompt, and for any later
   * token whose pass had to fill the KV cache again; "decode" for every other token.
   */
  phase: "prefill" | "decode";
  /** Rows the pass processed: the whole sequence without the cache or in a prefill, one in a cached decode step. */
  rows: number;
  /** GPU nanoseconds per kernel, on the passes profileEvery picked. */
  profile?: { name: string; ns: number }[];
}

/**
 * Whether a KV cache filled under one set of options can be used as it is under another.
 * The cache holds keys and values. They depend on the weights, so not across precisions;
 * they do not depend on which kernels computed them, beyond rounding. A change of the
 * many-row matmul kernel is still treated as a reason to refill, because the prefill is the
 * only pass that kernel takes part in with the cache on: refilling is how the change shows.
 */
export function cacheSurvives(before: EngineOptions, after: EngineOptions): boolean {
  return before.kvCache && after.kvCache && before.precision === after.precision && before.matmul === after.matmul;
}

/**
 * Generates one token at a time.
 *
 * Without the KV cache, every step is a full forward pass over the whole sequence so far,
 * so each token costs more than the one before. With it, the first step runs the prompt
 * once and fills the cache, and every later step runs only the newest token.
 *
 * The engine's options may be changed between tokens (engine.setOptions with keepCache).
 * Each step uses the options in force when it starts, and refills the cache with one
 * prefill over the text so far when the cache it has no longer applies.
 */
export async function* generate(engine: Engine, prompt: readonly number[], options: GenerateOptions): AsyncGenerator<GeneratedToken> {
  if (prompt.length === 0) throw new Error("The prompt must contain at least one token");
  const random = seededRandom(options.seed);
  let ids = [...prompt];
  let seen = engine.options;
  // Whether the engine's KV cache holds this sequence up to, and not including, its last token.
  let cacheHolds = false;
  // Decode passes since the options last changed.
  let decodes = 0;
  engine.reset();
  for (let n = 0; n < options.maxNewTokens; n++) {
    if (ids.length >= engine.maxTokens) {
      if (!options.slideTo) return;
      ids = ids.slice(ids.length - options.slideTo);
      cacheHolds = false;
    }
    if (options.signal?.aborted) return;
    const now = engine.options;
    if (now !== seen) {
      if (!cacheSurvives(seen, now)) cacheHolds = false;
      decodes = 0;
    }
    seen = now;
    if (engine.cachedLength !== ids.length - 1) cacheHolds = false;
    const rows = now.kvCache && cacheHolds ? 1 : ids.length;
    const phase = n === 0 || (now.kvCache && rows > 1) ? "prefill" : "decode";
    const run = { profile: options.profileEvery !== undefined && phase === "decode" && decodes++ % options.profileEvery === 0 };
    const start = performance.now();
    let result;
    if (!now.kvCache) {
      result = await engine.forward(ids, run);
    } else if (cacheHolds) {
      result = await engine.extend([ids[ids.length - 1]], run);
    } else {
      engine.reset();
      result = await engine.extend(ids, run);
      cacheHolds = true;
    }
    const id = sample(result.logits, options, random);
    const ms = performance.now() - start;
    yield { id, seqLen: ids.length, ms, phase, rows, profile: result.profile };
    if (options.stopAtEndOfText && id === END_OF_TEXT) return;
    ids.push(id);
  }
}
