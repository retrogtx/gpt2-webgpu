// GPT-2's byte-pair encoding. The engine is hand-written; the tokenizer is a library for now.
// r50k_base is the 50,257-token vocabulary GPT-2 shipped with.
import { decode as bpeDecode, encode as bpeEncode } from "gpt-tokenizer/encoding/r50k_base";

export const END_OF_TEXT = 50256;

/** Matches Hugging Face's GPT2Tokenizer, including treating a literal <|endoftext|> as the special token. */
export function encode(text: string): number[] {
  return bpeEncode(text, { allowedSpecial: "all" });
}

export function decode(ids: Iterable<number>): string {
  return bpeDecode(ids);
}
