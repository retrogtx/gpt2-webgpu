// Safetensors layout: an 8-byte little-endian u64 header length N, then N bytes of
// JSON, then the raw tensor bytes. Offsets in the JSON are relative to the end of the header.

export const DTYPE_BYTES = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  I16: 2,
  U16: 2,
  F16: 2,
  I32: 4,
  U32: 4,
  F32: 4,
  I64: 8,
  U64: 8,
  F64: 8,
} as const;

export type Dtype = keyof typeof DTYPE_BYTES;

export interface TensorInfo {
  name: string;
  dtype: Dtype;
  shape: number[];
  /** Offset from the start of the file. */
  byteOffset: number;
  byteLength: number;
}

export interface SafetensorsHeader {
  /** Offset of the first tensor byte from the start of the file. */
  dataStart: number;
  metadata: Record<string, string>;
  tensors: Map<string, TensorInfo>;
}

export interface SafetensorsFile extends SafetensorsHeader {
  buffer: ArrayBuffer;
}

const MAX_HEADER_BYTES = 100_000_000;

/** Reads the header length from the first 8 bytes of a file. */
export function headerLength(first8: Uint8Array): number {
  if (first8.byteLength < 8) throw new Error("safetensors: file is shorter than its 8-byte length prefix");
  const n = new DataView(first8.buffer, first8.byteOffset, 8).getBigUint64(0, true);
  if (n > BigInt(MAX_HEADER_BYTES)) throw new Error(`safetensors: header length ${n} is implausibly large`);
  return Number(n);
}

/**
 * Parses the header from the leading bytes of a file. `bytes` must hold at least the
 * 8-byte prefix and the whole JSON header; `fileSize` is used to bounds-check tensors.
 */
export function parseHeader(bytes: Uint8Array, fileSize: number): SafetensorsHeader {
  const n = headerLength(bytes);
  const dataStart = 8 + n;
  if (bytes.byteLength < dataStart) throw new Error("safetensors: header is truncated");
  const json: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(8, dataStart)));
  if (typeof json !== "object" || json === null || Array.isArray(json)) throw new Error("safetensors: header is not a JSON object");

  let metadata: Record<string, string> = {};
  const tensors = new Map<string, TensorInfo>();
  for (const [name, value] of Object.entries(json)) {
    if (name === "__metadata__") {
      metadata = value as Record<string, string>;
      continue;
    }
    const { dtype, shape, data_offsets } = value as { dtype: string; shape: number[]; data_offsets: [number, number] };
    if (!(dtype in DTYPE_BYTES)) throw new Error(`safetensors: tensor ${name} has unsupported dtype ${dtype}`);
    if (!Array.isArray(shape) || !shape.every((d) => Number.isInteger(d) && d >= 0)) throw new Error(`safetensors: tensor ${name} has a bad shape`);
    const [begin, end] = data_offsets;
    const byteLength = end - begin;
    const expected = shape.reduce((a, b) => a * b, 1) * DTYPE_BYTES[dtype as Dtype];
    if (byteLength !== expected) throw new Error(`safetensors: tensor ${name} spans ${byteLength} bytes but its shape and dtype need ${expected}`);
    if (begin < 0 || dataStart + end > fileSize) throw new Error(`safetensors: tensor ${name} lies outside the file`);
    tensors.set(name, { name, dtype: dtype as Dtype, shape, byteOffset: dataStart + begin, byteLength });
  }
  return { dataStart, metadata, tensors };
}

export function parseSafetensors(buffer: ArrayBuffer): SafetensorsFile {
  return { ...parseHeader(new Uint8Array(buffer), buffer.byteLength), buffer };
}

function info(file: SafetensorsFile, name: string, dtype: Dtype): TensorInfo {
  const t = file.tensors.get(name);
  if (!t) throw new Error(`safetensors: no tensor named ${name}`);
  if (t.dtype !== dtype) throw new Error(`safetensors: tensor ${name} is ${t.dtype}, expected ${dtype}`);
  return t;
}

/** The tensor's raw bytes as a view into the file, with no copy. */
export function tensorBytes(file: SafetensorsFile, name: string): Uint8Array {
  const t = file.tensors.get(name);
  if (!t) throw new Error(`safetensors: no tensor named ${name}`);
  return new Uint8Array(file.buffer, t.byteOffset, t.byteLength);
}

/** An F32 tensor as a Float32Array: a view when the data is 4-byte aligned, otherwise a copy. */
export function tensorF32(file: SafetensorsFile, name: string): Float32Array {
  const t = info(file, name, "F32");
  if (t.byteOffset % 4 === 0) return new Float32Array(file.buffer, t.byteOffset, t.byteLength / 4);
  return new Float32Array(file.buffer.slice(t.byteOffset, t.byteOffset + t.byteLength));
}
