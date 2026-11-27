import { describe, expect, it } from "vitest";
import { parseSafetensors, tensorBytes, tensorF32 } from "../src/safetensors.ts";

function build(header: object, data: Uint8Array, pad = 0): ArrayBuffer {
  const json = new TextEncoder().encode(JSON.stringify(header) + " ".repeat(pad));
  const out = new Uint8Array(8 + json.length + data.length);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  out.set(data, 8 + json.length);
  return out.buffer;
}

const values = new Float32Array([1, -2, 3.5, 4, 5, 6]);
const data = new Uint8Array(values.byteLength + 3);
data.set(new Uint8Array(values.buffer), 0);
data.set([7, 8, 9], values.byteLength);
const header = {
  __metadata__: { format: "pt" },
  b: { dtype: "U8", shape: [3], data_offsets: [24, 27] },
  a: { dtype: "F32", shape: [2, 3], data_offsets: [0, 24] },
};

describe("safetensors parser", () => {
  it("reads metadata, shapes, and values", () => {
    const file = parseSafetensors(build(header, data));
    expect(file.metadata).toEqual({ format: "pt" });
    expect([...file.tensors.keys()].sort()).toEqual(["a", "b"]);
    expect(file.tensors.get("a")).toMatchObject({ dtype: "F32", shape: [2, 3], byteLength: 24 });
    expect([...tensorF32(file, "a")]).toEqual([...values]);
    expect([...tensorBytes(file, "b")]).toEqual([7, 8, 9]);
  });

  it("returns the same values whether or not the data is 4-byte aligned", () => {
    for (let pad = 0; pad < 4; pad++) expect([...tensorF32(parseSafetensors(build(header, data, pad)), "a")]).toEqual([...values]);
  });

  it("rejects a tensor whose byte range disagrees with its shape", () => {
    const bad = { a: { dtype: "F32", shape: [2, 4], data_offsets: [0, 24] } };
    expect(() => parseSafetensors(build(bad, data))).toThrow(/spans 24 bytes/);
  });

  it("rejects a tensor that runs past the end of the file", () => {
    const bad = { a: { dtype: "F32", shape: [10], data_offsets: [0, 40] } };
    expect(() => parseSafetensors(build(bad, data))).toThrow(/outside the file/);
  });

  it("rejects a truncated header and a wrong dtype request", () => {
    expect(() => parseSafetensors(build(header, data).slice(0, 20))).toThrow(/truncated/);
    expect(() => tensorF32(parseSafetensors(build(header, data)), "b")).toThrow(/expected F32/);
  });
});
