import { END_OF_TEXT } from "../tokenizer.ts";
import type { Engine } from "./engine.ts";
import { sample, seededRandom, type SamplingOptions } from "./sample.ts";

export interface GenerateOptions extends SamplingOptions {
  maxNewTokens: number;
  seed: number;
  stopAtEndOfText: boolean;
  signal?: AbortSignal;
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
   * "prefill" for the first token, whose pass processes the whole prompt; "decode" for
   * every token after it.
   */
  phase: "prefill" | "decode";
}

/**
 * Generates one token at a time.
 *
 * Without the KV cache, every step is a full forward pass over the whole sequence so far,
 * so each token costs more than the one before. With it, the first step runs the prompt
 * once and fills the cache, and every later step runs only the newest token.
 */
export async function* generate(engine: Engine, prompt: readonly number[], options: GenerateOptions): AsyncGenerator<GeneratedToken> {
  if (prompt.length === 0) throw new Error("The prompt must contain at least one token");
  const random = seededRandom(options.seed);
  const ids = [...prompt];
  const useCache = engine.options.kvCache;
  engine.reset();
  for (let n = 0; n < options.maxNewTokens && ids.length < engine.maxTokens; n++) {
    if (options.signal?.aborted) return;
    const start = performance.now();
    const { logits } = useCache ? await engine.extend(n === 0 ? ids : [ids[ids.length - 1]]) : await engine.forward(ids);
    const id = sample(logits, options, random);
    const ms = performance.now() - start;
    yield { id, seqLen: ids.length, ms, phase: n === 0 ? "prefill" : "decode" };
    if (options.stopAtEndOfText && id === END_OF_TEXT) return;
    ids.push(id);
  }
}
