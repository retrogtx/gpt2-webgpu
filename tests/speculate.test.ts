import { describe, expect, it } from "vitest";
import { breakEvenAcceptance, expectedTokens, passTime } from "../src/bench/cost-model.ts";
import { NgramDrafter, nextDraftLength, replay, type SpeculationSettings } from "../src/engine/speculate.ts";

const drafterOn = (tokens: number[], options = { minMatch: 2, maxMatch: 16, candidates: 8 }) => {
  const drafter = new NgramDrafter(options);
  for (const token of tokens) drafter.observe(token);
  return drafter;
};

describe("NgramDrafter", () => {
  it("proposes nothing when the last tokens have not occurred before", () => {
    expect(drafterOn([1, 2, 3, 4, 5]).propose(4)).toEqual([]);
    expect(drafterOn([7]).propose(4)).toEqual([]);
    expect(drafterOn([]).propose(4)).toEqual([]);
  });
  it("proposes what followed the earlier occurrence, up to the length asked for", () => {
    const drafter = drafterOn([1, 2, 3, 4, 5, 9, 1, 2]);
    expect(drafter.propose(2)).toEqual([3, 4]);
    expect(drafter.propose(4)).toEqual([3, 4, 5, 9]);
    expect(drafter.propose(0)).toEqual([]);
  });
  it("does not fire on a match shorter than minMatch", () => {
    expect(drafterOn([1, 2, 3, 8, 2]).propose(3)).toEqual([]);
    expect(drafterOn([1, 2, 3, 8, 2], { minMatch: 1, maxMatch: 16, candidates: 8 }).propose(2)).toEqual([3, 8]);
  });
  it("continues a text that repeats with a short period past its own end", () => {
    expect(drafterOn([5, 6, 7, 5, 6, 7, 5, 6]).propose(7)).toEqual([7, 5, 6, 7, 5, 6, 7]);
  });
  it("prefers the occurrence whose preceding tokens agree furthest back", () => {
    // "2 3" was followed by 30 after "1", and later by 40 after "9". The text now ends "1 2 3".
    const tokens = [1, 2, 3, 30, 0, 9, 2, 3, 40, 0, 1, 2, 3];
    expect(drafterOn(tokens).propose(1)).toEqual([30]);
    // With one candidate only the most recent occurrence is looked at.
    expect(drafterOn(tokens, { minMatch: 2, maxMatch: 16, candidates: 1 }).propose(1)).toEqual([40]);
  });
  it("takes the most recent of equally long matches", () => {
    expect(drafterOn([2, 3, 30, 0, 2, 3, 40, 0, 2, 3]).propose(1)).toEqual([40]);
  });
  it("rejects options that cannot work", () => {
    expect(() => new NgramDrafter({ minMatch: 0, maxMatch: 16, candidates: 8 })).toThrow();
    expect(() => new NgramDrafter({ minMatch: 4, maxMatch: 2, candidates: 8 })).toThrow();
  });
});

describe("nextDraftLength", () => {
  const adaptive: SpeculationSettings = { enabled: true, policy: "adaptive", minDraft: 1, maxDraft: 8 };
  it("is always maxDraft with the fixed policy", () => {
    const fixed: SpeculationSettings = { ...adaptive, policy: "fixed" };
    expect(nextDraftLength(fixed, null)).toBe(8);
    expect(nextDraftLength(fixed, { asked: 8, drafted: 8, accepted: 0 })).toBe(8);
  });
  it("starts at minDraft, doubles after a fully accepted draft, and stops at maxDraft", () => {
    expect(nextDraftLength(adaptive, null)).toBe(1);
    expect(nextDraftLength(adaptive, { asked: 1, drafted: 1, accepted: 1 })).toBe(2);
    expect(nextDraftLength(adaptive, { asked: 2, drafted: 2, accepted: 2 })).toBe(4);
    expect(nextDraftLength(adaptive, { asked: 8, drafted: 8, accepted: 8 })).toBe(8);
  });
  it("goes back to minDraft after a rejection", () => {
    expect(nextDraftLength(adaptive, { asked: 8, drafted: 8, accepted: 7 })).toBe(1);
  });
  it("never starts above maxDraft", () => {
    expect(nextDraftLength({ ...adaptive, minDraft: 4, maxDraft: 2 }, null)).toBe(2);
  });
});

describe("replay", () => {
  const fixed = (k: number): SpeculationSettings => ({ enabled: true, policy: "fixed", minDraft: k, maxDraft: k });
  const pairs = () => new NgramDrafter({ minMatch: 2, maxMatch: 16, candidates: 8 });
  it("covers every token after the first generated one exactly once", () => {
    const tokens = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 3, 4, 7, 7, 7, 7];
    for (const k of [1, 2, 4, 8]) {
      const passes = replay(tokens, 5, fixed(k), pairs());
      expect(passes.reduce((total, pass) => total + pass.accepted + 1, 0)).toBe(tokens.length - 5 - 1);
      for (const pass of passes) {
        expect(pass.rows).toBe(pass.drafted + 1);
        expect(pass.accepted).toBeLessThanOrEqual(pass.drafted);
      }
    }
  });
  it("accepts a correct draft, and stops a wrong one at the first wrong token", () => {
    // Prompt "1 2 3 4 1"; the first generated token, 2, comes from the prefill. The text then
    // ends "1 2", which was followed by "3 4 1 2": the draft is right for 3, 4 and wrong at 9.
    const passes = replay([1, 2, 3, 4, 1, 2, 3, 4, 9, 5], 5, fixed(4), pairs());
    expect(passes[0]).toEqual({ rows: 4, drafted: 3, accepted: 2 });
    expect(passes[1]).toEqual({ rows: 1, drafted: 0, accepted: 0 });
    expect(passes).toHaveLength(2);
  });
  it("is all one-row passes on a text that never repeats", () => {
    const passes = replay([1, 2, 3, 4, 5, 6, 7, 8], 2, fixed(4), pairs());
    expect(passes).toEqual(Array.from({ length: 5 }, () => ({ rows: 1, drafted: 0, accepted: 0 })));
  });
  it("does not draft past the end of the text", () => {
    const tokens = [5, 6, 5, 6, 5, 6, 5, 6, 5, 6, 5, 6];
    let at = 5;
    for (const pass of replay(tokens, 4, fixed(8), pairs())) {
      expect(at + pass.drafted).toBeLessThan(tokens.length);
      at += pass.accepted + 1;
    }
    expect(at).toBe(tokens.length);
  });
});

describe("the cost model", () => {
  it("expects 1 + p + ... + p^k tokens from a pass", () => {
    expect(expectedTokens(0, 4)).toBe(1);
    expect(expectedTokens(1, 4)).toBe(5);
    expect(expectedTokens(0.5, 2)).toBeCloseTo(1.75, 12);
  });
  it("finds the acceptance rate at which a draft pass breaks even", () => {
    expect(breakEvenAcceptance(1, 4)).toBe(0);
    expect(breakEvenAcceptance(0.9, 4)).toBe(0);
    expect(breakEvenAcceptance(5, 4)).toBe(1);
    expect(breakEvenAcceptance(1.75, 2)).toBeCloseTo(0.5, 9);
    expect(breakEvenAcceptance(1.2, 1)).toBeCloseTo(0.2, 9);
  });
  it("interpolates pass times between measured row counts and extends the last slope", () => {
    const measured = [
      { rows: 1, ms: 3 },
      { rows: 3, ms: 5 },
      { rows: 9, ms: 11 },
    ];
    expect(passTime(measured, 1)).toBe(3);
    expect(passTime(measured, 2)).toBe(4);
    expect(passTime(measured, 6)).toBe(8);
    expect(passTime(measured, 12)).toBe(14);
  });
});
