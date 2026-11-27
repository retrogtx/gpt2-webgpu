import type { TracedTensor } from "../engine/engine.ts";
import { topK } from "../engine/sample.ts";
import type { SafetensorsFile } from "../safetensors.ts";
import { tensorF32, type ReferencePrompt, type ReferenceTensor } from "./reference.ts";

/**
 * A tensor passes when its largest absolute error is at most
 *   max(NOISE_FACTOR * fp64_max_abs_err, FLOOR_REL * max(1, largest |reference value|)).
 *
 * The engine and PyTorch both compute in fp32 but add their products in different orders,
 * so they legitimately differ by rounding, and how much depends on the tensor: residual
 * values near 3000 carry absolute errors near 1e-3, while attention probabilities carry
 * errors near 1e-6. Instead of guessing one number for all of them, the reference script
 * measures the rounding scale at every tensor by rerunning PyTorch in fp64 and recording
 * how far fp32 PyTorch is from it (fp64_max_abs_err).
 *
 * Two correct fp32 implementations are each about that far from the exact answer, so
 * they sit within a small multiple of it from each other; on this model the engine
 * measures at most 3.8x. NOISE_FACTOR = 10 leaves room above that while staying far below
 * real bugs: a wrong layernorm epsilon is caught at the first layernorm (see
 * `pnpm compare --inject eps`), and exact GELU in place of the tanh form differs by up to
 * 4.7e-4, against a tolerance near 3e-5 at the first activation.
 *
 * FLOOR_REL covers tensors where fp32 PyTorch is almost exact (the embedding sum), so the
 * measured scale is close to zero: 1e-6 of the largest value is about 8 fp32 ulps.
 */
export const NOISE_FACTOR = 10;
export const FLOOR_REL = 1e-6;
export const TOLERANCE_RULE = `max abs err <= max(${NOISE_FACTOR} x fp32-vs-fp64 PyTorch gap, ${FLOOR_REL} x max(1, max |reference|))`;

export function tolerance(ref: ReferenceTensor): number {
  return Math.max(NOISE_FACTOR * ref.fp64_max_abs_err, FLOOR_REL * Math.max(1, ref.max_abs));
}

/**
 * The prompts of a quantized dump, with each tensor's rounding scale taken as the larger of
 * the gap measured in that dump and the gap measured at the same tensor in the fp32 dump.
 *
 * One fp32-to-fp64 gap is a single sample of the rounding scale, and where one huge element
 * decides a tensor's largest error the sample can land near zero. With int8 weights on the
 * short prompt it did: the residual stream's largest element (2,480, in block 2) came out
 * 0.4 fp32 ulps from fp64, where the same element with fp32 weights is 22 ulps away. The
 * computation rounds no less because its weights were quantized, so the quantized
 * comparisons are held to the scale measured either way. Without this the int8 engine
 * fails 4 tensors by at most 8%, each on that element, 11 ulps from PyTorch.
 */
export function withFp32RoundingScale(own: ReferencePrompt[], fp32: ReferencePrompt[]): ReferencePrompt[] {
  return own.map((prompt) => {
    const base = new Map(fp32.find((p) => p.name === prompt.name)?.tensors.map((t) => [t.name, t.fp64_max_abs_err]));
    return { ...prompt, tensors: prompt.tensors.map((t) => ({ ...t, fp64_max_abs_err: Math.max(t.fp64_max_abs_err, base.get(t.name) ?? 0) })) };
  });
}

export interface TensorRow {
  name: string;
  shape: number[];
  maxAbsErr: number;
  meanAbsErr: number;
  refMaxAbs: number;
  fp64MaxAbsErr: number;
  tolerance: number;
  pass: boolean;
  note?: string;
}

export interface PromptResult {
  name: string;
  tokens: number;
  rows: TensorRow[];
  firstFailure: string | null;
  worst: { name: string; maxAbsErr: number; ratioToTolerance: number };
  top1: { expected: number; got: number; match: boolean };
  top5: { expected: number[]; got: number[]; match: boolean; maxLogitErr: number };
  argmaxMatches: number;
  pass: boolean;
}

export function compareTensor(ref: ReferenceTensor, expected: Float32Array, got: TracedTensor | undefined): TensorRow {
  const row: TensorRow = {
    name: ref.name,
    shape: ref.shape,
    maxAbsErr: Infinity,
    meanAbsErr: Infinity,
    refMaxAbs: ref.max_abs,
    fp64MaxAbsErr: ref.fp64_max_abs_err,
    tolerance: tolerance(ref),
    pass: false,
  };
  if (!got) return { ...row, note: "engine produced no tensor with this name" };
  if (got.shape.length !== ref.shape.length || got.shape.some((d, i) => d !== ref.shape[i])) {
    return { ...row, note: `shape ${JSON.stringify(got.shape)} != ${JSON.stringify(ref.shape)}` };
  }
  let max = 0;
  let sum = 0;
  let nonFinite = 0;
  for (let i = 0; i < expected.length; i++) {
    const err = Math.abs(got.data[i] - expected[i]);
    if (!Number.isFinite(err)) {
      nonFinite++;
      continue;
    }
    if (err > max) max = err;
    sum += err;
  }
  if (nonFinite > 0) return { ...row, note: `${nonFinite} non-finite values` };
  row.maxAbsErr = max;
  row.meanAbsErr = sum / expected.length;
  row.pass = max <= row.tolerance;
  return row;
}

/**
 * Stitches the traces of several cached passes into whole-sequence tensors shaped like the
 * reference, so a prefill followed by one-token decode steps is compared row by row with
 * the same code as a full forward pass. Each step's rows land at its sequence positions;
 * rows no step produced stay NaN and fail the comparison.
 */
export function assembleRows(tensors: ReferenceTensor[], steps: { start: number; trace: Map<string, TracedTensor> }[]): Map<string, TracedTensor> {
  const assembled = new Map<string, TracedTensor>();
  for (const ref of tensors) {
    const data = new Float32Array(ref.shape.reduce((a, b) => a * b, 1)).fill(NaN);
    for (const { start, trace } of steps) {
      const part = trace.get(ref.name);
      if (!part) continue;
      if (ref.shape.length === 3) {
        // Attention probabilities: the step holds (head, new row, every position so far);
        // the reference holds (head, row, every position), zero after the row's own position.
        const [heads, rows, total] = part.shape;
        const t = ref.shape[1];
        for (let h = 0; h < heads; h++) {
          for (let i = 0; i < rows; i++) {
            const target = (h * t + start + i) * t;
            data.fill(0, target, target + t);
            data.set(part.data.subarray((h * rows + i) * total, (h * rows + i + 1) * total), target);
          }
        }
      } else {
        data.set(part.data, start * ref.shape[1]);
      }
    }
    assembled.set(ref.name, { shape: ref.shape, data });
  }
  return assembled;
}

export function comparePrompt(prompt: ReferencePrompt, reference: SafetensorsFile, trace: Map<string, TracedTensor>): PromptResult {
  const rows = prompt.tensors.map((t) => compareTensor(t, tensorF32(reference, t.name), trace.get(t.name)));
  const worstRow = rows.reduce((a, b) => (b.maxAbsErr / b.tolerance > a.maxAbsErr / a.tolerance ? b : a));

  const t = prompt.token_ids.length;
  const logits = trace.get("logits");
  const vocab = prompt.tensors.find((x) => x.name === "logits")!.shape[1];
  const last = logits ? logits.data.subarray((t - 1) * vocab, t * vocab) : new Float32Array(vocab);
  const gotTop5 = topK(last, 5);
  let argmaxMatches = 0;
  if (logits) {
    for (let pos = 0; pos < t; pos++) {
      const row = logits.data.subarray(pos * vocab, (pos + 1) * vocab);
      if (topK(row, 1)[0] === prompt.argmax_per_position[pos]) argmaxMatches++;
    }
  }
  const top1 = { expected: prompt.top5_ids[0], got: gotTop5[0], match: gotTop5[0] === prompt.top5_ids[0] };
  const top5 = {
    expected: prompt.top5_ids,
    got: gotTop5,
    match: gotTop5.every((id, i) => id === prompt.top5_ids[i]),
    maxLogitErr: Math.max(...prompt.top5_ids.map((id, i) => Math.abs(last[id] - prompt.top5_logits[i]))),
  };
  const firstFailure = rows.find((r) => !r.pass)?.name ?? null;
  return {
    name: prompt.name,
    tokens: t,
    rows,
    firstFailure,
    worst: { name: worstRow.name, maxAbsErr: worstRow.maxAbsErr, ratioToTolerance: worstRow.maxAbsErr / worstRow.tolerance },
    top1,
    top5,
    argmaxMatches,
    pass: firstFailure === null && top1.match && top5.match && argmaxMatches === t,
  };
}
