import { describe, expect, it } from "vitest";
import { argmax, sample, seededRandom, topK } from "../src/engine/sample.ts";

const logits = new Float32Array([0.5, 3, -1, 3, 2.5, 0, 1]);

describe("sampling", () => {
  it("argmax returns the first of tied maxima", () => {
    expect(argmax(logits)).toBe(1);
  });

  it("topK returns the k largest in descending order", () => {
    expect(topK(logits, 3)).toEqual([1, 3, 4]);
    expect(topK(logits, 100)).toEqual([1, 3, 4, 6, 0, 5, 2]);
  });

  it("temperature 0 is greedy", () => {
    expect(sample(logits, { temperature: 0, topK: 0 }, seededRandom(1))).toBe(1);
  });

  it("never leaves the top k", () => {
    const random = seededRandom(7);
    const seen = new Set<number>();
    for (let i = 0; i < 2000; i++) seen.add(sample(logits, { temperature: 5, topK: 3 }, random));
    expect([...seen].sort()).toEqual([1, 3, 4]);
  });

  it("draws in proportion to softmax(logits / temperature)", () => {
    const random = seededRandom(42);
    const temperature = 0.8;
    const counts = new Array(logits.length).fill(0);
    const draws = 200_000;
    for (let i = 0; i < draws; i++) counts[sample(logits, { temperature, topK: 0 }, random)]++;
    const weights = Array.from(logits, (v) => Math.exp(v / temperature));
    const total = weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < logits.length; i++) expect(counts[i] / draws).toBeCloseTo(weights[i] / total, 2);
  });

  it("is repeatable for a seed", () => {
    const run = (seed: number) => {
      const random = seededRandom(seed);
      return Array.from({ length: 20 }, () => sample(logits, { temperature: 1, topK: 5 }, random));
    };
    expect(run(3)).toEqual(run(3));
    expect(run(3)).not.toEqual(run(4));
  });
});
