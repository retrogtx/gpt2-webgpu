import { describe, expect, it } from "vitest";
import { digest, quantize, roundHalfEven } from "../src/model/quantize.ts";

describe("roundHalfEven", () => {
  it("sends ties to the even integer, as numpy's rint does", () => {
    expect([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5].map(roundHalfEven).map((v) => v + 0)).toEqual([0, 2, 2, 4, 0, -2, -2, -4]);
  });
  it("rounds everything else to the nearest integer", () => {
    expect([0.49, 0.51, -0.49, -0.51, 126.7, -126.7, 3].map(roundHalfEven).map((v) => v + 0)).toEqual([0, 1, 0, -1, 127, -127, 3]);
  });
});

describe("quantize", () => {
  // 2 rows x 4 columns.
  const w = new Float32Array([1, -2, 0.5, 0, -0.25, 4, 0.125, 0]);

  it("fp16 rounds each weight to the nearest half-precision float", () => {
    const { data, scale } = quantize(new Float32Array([1, 0.1, -3.5, 65504]), 1, 4, "rows", "fp16");
    expect(scale).toBeNull();
    // 0.1 is not a half-precision float; its nearest one is 0x2e66.
    expect(Array.from(new Uint16Array(data.buffer))).toEqual([0x3c00, 0x2e66, 0xc300, 0x7bff]);
  });

  it("int8 with outputs as rows takes one scale per row", () => {
    const { data, scale } = quantize(w, 2, 4, "rows", "int8");
    expect(Array.from(scale!)).toEqual([Math.fround(2 / 127), Math.fround(4 / 127)]);
    expect(Array.from(new Int8Array(data.buffer))).toEqual([64, -127, 32, 0, -8, 127, 4, 0]);
  });

  it("int8 with outputs as columns takes one scale per column, and 1 for a column of zeros", () => {
    const { data, scale } = quantize(w, 2, 4, "columns", "int8");
    expect(Array.from(scale!)).toEqual([Math.fround(1 / 127), Math.fround(4 / 127), Math.fround(0.5 / 127), 1]);
    expect(Array.from(new Int8Array(data.buffer))).toEqual([127, -64, 127, 0, -32, 127, 32, 0]);
  });

  it("int8-tensor uses the matrix's largest weight for every output", () => {
    const { data, scale } = quantize(w, 2, 4, "columns", "int8-tensor");
    expect(Array.from(scale!)).toEqual(new Array(4).fill(Math.fround(4 / 127)));
    expect(Array.from(new Int8Array(data.buffer))).toEqual([32, -64, 16, 0, -8, 127, 4, 0]);
  });

  it("never stores -128", () => {
    const { data } = quantize(new Float32Array([-1, 1, -0.999, 0.999]), 1, 4, "rows", "int8");
    expect(Array.from(new Int8Array(data.buffer))).toEqual([-127, 127, -127, 127]);
  });

  it("rejects a matrix whose size does not match", () => {
    expect(() => quantize(w, 3, 4, "rows", "int8")).toThrow(/3 x 4/);
  });
});

describe("digest", () => {
  it("hashes the stored bytes followed by the scales", async () => {
    // SHA-256 of the bytes 01 02 03 04 followed by 1.0f little-endian (00 00 80 3f).
    const withScale = await digest({ data: new Uint8Array([1, 2, 3, 4]), scale: new Float32Array([1]) });
    const concatenated = await digest({ data: new Uint8Array([1, 2, 3, 4, 0, 0, 0x80, 0x3f]), scale: null });
    expect(withScale).toBe(concatenated);
    expect(await digest({ data: new Uint8Array([]), scale: null })).toBe("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  });
});
