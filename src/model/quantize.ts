/**
 * Weight quantization, done in the browser from the fp32 checkpoint.
 *
 * The rules are the same as in python/quantize.py, and the two are held to each other by
 * SHA-256: the reference scripts record a digest of every quantized tensor, and pnpm
 * compare checks that the engine's quantized weights on the GPU have the same digests.
 *
 * fp16: every weight rounded to the nearest half-precision float.
 * int8: q = round(w / scale) clamped to -127..127, with scale = max|w| / 127 taken over
 * one output's weights (one row of the matrix in the usual (out, in) sense). The stored
 * weight is the int8 q, and its value is q * scale.
 * int8-tensor: the same with one scale for the whole matrix. It exists to show why the
 * scale is per row.
 */
export type Storage = "fp32" | "fp16" | "int8" | "int8-tensor";

/** A precision the engine can run at: how the block matrices and the token table are each stored. */
export type Precision = Storage | "int8-mixed";

export const PRECISIONS: Precision[] = ["fp32", "fp16", "int8", "int8-mixed", "int8-tensor"];

/**
 * The 48 block matrices and the token table, which is both the embedding and the output
 * head. int8-mixed keeps the table in fp16, because nearly all of int8's quality loss is in
 * the table (python/int8_scale_choices.py).
 */
export const STORAGE: Record<Precision, { blocks: Storage; table: Storage }> = {
  fp32: { blocks: "fp32", table: "fp32" },
  fp16: { blocks: "fp16", table: "fp16" },
  int8: { blocks: "int8", table: "int8" },
  "int8-mixed": { blocks: "int8", table: "fp16" },
  "int8-tensor": { blocks: "int8-tensor", table: "int8-tensor" },
};

export const PRECISION_LABELS: Record<Precision, string> = {
  fp32: "fp32: as trained",
  fp16: "fp16: half the bytes",
  int8: "int8: a quarter of the bytes, one scale per row",
  "int8-mixed": "int8 blocks, fp16 token table",
  "int8-tensor": "int8, one scale per matrix (for comparison)",
};

export interface Quantized {
  /** The weights as the GPU buffer holds them, in the matrix's own element order. */
  data: Uint8Array<ArrayBuffer>;
  /** One scale per output, for the int8 modes. */
  scale: Float32Array<ArrayBuffer> | null;
}

/** Rounds to the nearest integer, a tie going to the even one, as numpy's rint does. */
export function roundHalfEven(value: number): number {
  const rounded = Math.round(value);
  return Math.abs(value % 1) === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded;
}

/**
 * Quantizes a rows x cols matrix. outputsAre says whether one output's weights are a
 * column (the block matrices, stored (in, out)) or a row (the embedding table).
 */
export function quantize(w: Float32Array, rows: number, cols: number, outputsAre: "columns" | "rows", storage: Exclude<Storage, "fp32">): Quantized {
  if (w.length !== rows * cols) throw new Error("quantize: " + w.length + " values for a " + rows + " x " + cols + " matrix");
  if (storage === "fp16") return { data: new Uint8Array(new Float16Array(w).buffer), scale: null };

  const outputs = outputsAre === "columns" ? cols : rows;
  const perOutput = storage === "int8";
  // Which scale an element uses: its output's, or the single one.
  const scaleOfRow = (r: number) => (perOutput && outputsAre === "rows" ? r : 0);
  const scaleOfCol = (c: number) => (perOutput && outputsAre === "columns" ? c : 0);
  const scales = new Float32Array(perOutput ? outputs : 1);
  for (let r = 0, i = 0; r < rows; r++) {
    const base = scaleOfRow(r);
    for (let c = 0; c < cols; c++, i++) {
      const magnitude = Math.abs(w[i]);
      const at = base + scaleOfCol(c);
      if (magnitude > scales[at]) scales[at] = magnitude;
    }
  }
  // Math.fround of a double quotient of two fp32 values is their fp32 quotient, which is what numpy computes.
  for (let s = 0; s < scales.length; s++) scales[s] = Math.fround(scales[s] / 127) || 1;

  const q = new Int8Array(w.length);
  for (let r = 0, i = 0; r < rows; r++) {
    const base = scaleOfRow(r);
    for (let c = 0; c < cols; c++, i++) {
      q[i] = Math.max(-127, Math.min(127, roundHalfEven(Math.fround(w[i] / scales[base + scaleOfCol(c)]))));
    }
  }
  return { data: new Uint8Array(q.buffer), scale: perOutput ? scales : new Float32Array(outputs).fill(scales[0]) };
}

/** SHA-256 of a quantized tensor as stored, followed by its scales: the digest python/quantize.py records. */
export async function digest(quantized: Quantized): Promise<string> {
  const scale = quantized.scale ? new Uint8Array(quantized.scale.buffer) : new Uint8Array(0);
  const bytes = new Uint8Array(quantized.data.length + scale.length);
  bytes.set(quantized.data);
  bytes.set(scale, quantized.data.length);
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
