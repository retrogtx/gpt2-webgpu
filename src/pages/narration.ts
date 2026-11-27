// The page's one line of narration: what a switch changed, in plain words, and why the number moves.
import { BASELINE_OPTIONS, type EngineOptions } from "../engine/engine.ts";

export interface Line {
  /** The small label over the sentence. */
  step: string;
  text: string;
  /** The short label the running chart writes at the switch. */
  mark: string;
}

export const EVERYTHING_ON: EngineOptions = { matmul: "blocked", matvec: "split", others: "fast", logits: "last", kvCache: true, precision: "int8-mixed" };
export const same = (a: EngineOptions, b: EngineOptions) => (Object.keys(a) as (keyof EngineOptions)[]).every((key) => a[key] === b[key]);

const PRECISION: Record<string, string> = {
  fp32: "The weights as trained: 498 MB, and every token reads nearly all of it.",
  fp16: "The weights in half the bytes, so each token has half as much memory to read. Watch tokens per second against gigabytes per second.",
  int8: "The weights in a quarter of the bytes. Still less to read, but one next-token choice in seven now differs from fp32.",
  "int8-mixed": "int8 for the big matrices, fp16 for the token table: a third of the bytes, and 98% of next-token choices stay the same.",
};
const MATMUL: Record<string, string> = {
  naive: "The prompt's matmul is back to one GPU thread per output, loading every value it needs alone.",
  tiled: "The prompt's matmul now copies its inputs tile by tile into storage a workgroup shares. It shows in prefill, the pass over the prompt.",
  blocked: "The prompt's matmul now computes a 4 × 4 block per GPU thread, so every value it loads is used eight times. It shows in prefill, the pass over the prompt.",
};

/** The line for one change of the switches, or null when nothing changed. */
export function describeChange(before: EngineOptions, after: EngineOptions, speculateBefore: boolean, speculateAfter: boolean): Line | null {
  const lines: Line[] = [];
  if (before.kvCache !== after.kvCache) {
    lines.push(after.kvCache
      ? { step: "Step 1 · KV cache", mark: "KV cache", text: "The KV cache keeps what earlier tokens computed, so a new token runs one row instead of the whole text again." }
      : { step: "Step 1 · KV cache off", mark: "no cache", text: "Without the KV cache, every new token reruns the whole text, so each token costs more than the last." });
  }
  if (before.logits !== after.logits) {
    lines.push(after.logits === "last"
      ? { step: "Step 1 · Last-position logits", mark: "last logits", text: "Only the last position gets the 50,257-way output now. Nobody reads the others." }
      : { step: "Step 1 · Logits for every position", mark: "all logits", text: "Every position gets the 50,257-way output again, though only the last one is read." });
  }
  if (before.matmul !== after.matmul) lines.push({ step: "Step 2 · Matmul for the prompt", mark: after.matmul + " matmul", text: MATMUL[after.matmul] ?? "The prompt's matmul kernel is now " + after.matmul + "." });
  if (before.matvec !== after.matvec) {
    lines.push(after.matvec === "naive"
      ? { step: "Step 2 · Matmul for each token", mark: "naive matvec", text: "One GPU thread per output again: each walks a whole row of weights alone while most of the GPU waits." }
      : { step: "Step 2 · Matmul for each token", mark: after.matvec, text: "For a single new token, 64 GPU threads now share each output, so one row keeps the whole GPU busy." });
  }
  if (before.others !== after.others) {
    lines.push(after.others === "fast"
      ? { step: "Step 3 · Layernorm and attention", mark: "fast kernels", text: "Layernorm and attention now share each row across a workgroup, where one thread used to walk it alone." }
      : { step: "Step 3 · Layernorm and attention", mark: "slow kernels", text: "Layernorm and attention are back on their first kernels: one thread walks each row alone." });
  }
  if (before.precision !== after.precision) lines.push({ step: "Step 4 · " + after.precision + " weights", mark: after.precision, text: PRECISION[after.precision] ?? "Weights stored as " + after.precision + "." });
  if (speculateBefore !== speculateAfter) {
    lines.push(speculateAfter
      ? { step: "Step 5 · Speculative decoding", mark: "speculative", text: "Speculative decoding guesses the next tokens by copying what followed the same words earlier, and checks the whole guess in one pass. The text stays the same." }
      : { step: "Step 5 · Speculative decoding off", mark: "no drafts", text: "Speculative decoding is off: one token per pass again." });
  }
  if (lines.length === 0) return null;
  if (lines.length === 1) return lines[0];
  if (same(after, EVERYTHING_ON) && speculateAfter) return { step: "Everything on", mark: "everything on", text: "Everything on: the KV cache, the fast kernels, int8 weights with an fp16 token table, and speculative decoding." };
  if (same(after, BASELINE_OPTIONS) && !speculateAfter) return { step: "The naive baseline", mark: "naive baseline", text: "The naive baseline, every switch off. To write one more token, it reruns the whole text." };
  if (lines.length === 2) return { step: lines[0].step.split(" · ")[0] + " · " + lines.map((line) => line.mark).join(" and "), mark: lines.map((line) => line.mark).join(", "), text: lines[lines.length - 1].text };
  return { step: lines.length + " switches", mark: lines.length + " switches", text: lines.length + " switches changed at once: " + lines.map((line) => line.mark).join(", ") + "." };
}

export const describeOptions = (o: EngineOptions, speculate: boolean) =>
  (speculate ? "speculative decoding, " : "") + "KV cache " + (o.kvCache ? "on" : "off") + ", logits " + o.logits + ", matmul " + o.matmul + " / " + o.matvec + ", layernorm and attention " + o.others + ", weights " + o.precision;
