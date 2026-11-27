export interface SamplingOptions {
  /** 0 selects the most likely token every time (greedy). */
  temperature: number;
  /** Keep only the k most likely tokens before sampling. 0 keeps the whole vocabulary. */
  topK: number;
}

/** Index of the largest logit; the lowest index wins a tie. */
export function argmax(logits: Float32Array): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return best;
}

/** Indices of the k largest logits, largest first. */
export function topK(logits: Float32Array, k: number): number[] {
  const kept: number[] = [];
  for (let i = 0; i < logits.length; i++) {
    if (kept.length === k && logits[i] <= logits[kept[k - 1]]) continue;
    let at = kept.length;
    while (at > 0 && logits[kept[at - 1]] < logits[i]) at--;
    kept.splice(at, 0, i);
    if (kept.length > k) kept.pop();
  }
  return kept;
}

/** Small seeded generator (mulberry32) so a sampled run can be repeated. */
export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

/** Draws a token from softmax(logits / temperature) restricted to the top k. */
export function sample(logits: Float32Array, options: SamplingOptions, random: () => number): number {
  if (options.temperature <= 0) return argmax(logits);
  const candidates = options.topK > 0 && options.topK < logits.length ? topK(logits, options.topK) : Array.from(logits.keys());
  let max = -Infinity;
  for (const i of candidates) max = Math.max(max, logits[i]);
  const weights = candidates.map((i) => Math.exp((logits[i] - max) / options.temperature));
  let remaining = random() * weights.reduce((a, b) => a + b, 0);
  for (let n = 0; n < candidates.length; n++) {
    remaining -= weights[n];
    if (remaining < 0) return candidates[n];
  }
  return candidates[candidates.length - 1];
}
