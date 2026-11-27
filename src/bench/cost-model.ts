// The arithmetic of when checking a draft pays, from measured pass times.

/**
 * Tokens a pass with a k-token draft is expected to emit when every draft token is right
 * with probability p, independently: the model's own token, plus each draft token that it
 * and all the ones before it were right. 1 + p + p^2 + ... + p^k.
 */
export function expectedTokens(p: number, k: number): number {
  let total = 0;
  let run = 1;
  for (let i = 0; i <= k; i++) {
    total += run;
    run *= p;
  }
  return total;
}

/**
 * The per-token acceptance probability at which a pass with a k-token draft emits tokens at
 * the same rate as one-token passes, given that it costs `ratio` times as much as one.
 * Above it drafting is faster, below it slower. 0 when the draft pass costs no more than a
 * one-token pass; 1 when it costs as much as the k + 1 tokens it can emit at best.
 */
export function breakEvenAcceptance(ratio: number, k: number): number {
  if (ratio <= 1) return 0;
  if (ratio >= k + 1) return 1;
  let low = 0;
  let high = 1;
  for (let i = 0; i < 60; i++) {
    const mid = (low + high) / 2;
    if (expectedTokens(mid, k) < ratio) low = mid;
    else high = mid;
  }
  return (low + high) / 2;
}

/** Pass time for any row count, interpolated between the measured ones and extended past the last by its slope. */
export function passTime(measured: { rows: number; ms: number }[], rows: number): number {
  const points = [...measured].sort((a, b) => a.rows - b.rows);
  if (points.length === 0) throw new Error("No measured pass times");
  if (points.length === 1 || rows <= points[0].rows) return points[0].ms;
  let i = points.findIndex((point) => point.rows >= rows);
  if (i === -1) i = points.length - 1;
  const a = points[i - 1];
  const b = points[i];
  return a.ms + ((b.ms - a.ms) * (rows - a.rows)) / (b.rows - a.rows);
}
