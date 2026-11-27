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
  /** Length of the sequence the forward pass ran over to produce this token. */
  seqLen: number;
  /**
   * Wall-clock milliseconds for this token: from starting the forward pass to holding the
   * sampled id, so it includes the GPU work, the logits readback, and sampling.
   */
  ms: number;
}

/**
 * Generates one token at a time. With no KV cache, every step is a full forward pass over
 * the whole sequence so far, so each token costs more than the one before it.
 */
export async function* generate(engine: Engine, prompt: readonly number[], options: GenerateOptions): AsyncGenerator<GeneratedToken> {
  if (prompt.length === 0) throw new Error("The prompt must contain at least one token");
  const random = seededRandom(options.seed);
  const ids = [...prompt];
  for (let n = 0; n < options.maxNewTokens && ids.length < engine.maxTokens; n++) {
    if (options.signal?.aborted) return;
    const start = performance.now();
    const { logits } = await engine.forward(ids);
    const id = sample(logits, options, random);
    const ms = performance.now() - start;
    yield { id, seqLen: ids.length, ms };
    if (options.stopAtEndOfText && id === END_OF_TEXT) return;
    ids.push(id);
  }
}
