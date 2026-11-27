import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { decode, encode } from "../src/tokenizer.ts";

// Written by python/dump_reference.py from Hugging Face's GPT2TokenizerFast.
const fixture = JSON.parse(readFileSync(join(import.meta.dirname, "fixtures", "tokenizer.json"), "utf8")) as {
  cases: { text: string; ids: number[] }[];
};

describe("tokenizer matches the Python tokenizer", () => {
  it.each(fixture.cases.map((c) => [JSON.stringify(c.text).slice(0, 60), c] as const))("%s", (_label, c) => {
    expect(encode(c.text)).toEqual(c.ids);
    expect(decode(c.ids)).toEqual(c.text);
  });
});
