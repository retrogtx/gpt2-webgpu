import { END_OF_TEXT } from "../tokenizer.ts";
import { MAX_ROWS_WITH_LOGITS, type Engine, type EngineOptions } from "./engine.ts";
import { sample, seededRandom, type SamplingOptions } from "./sample.ts";
import { nextDraftLength, type Drafter, type SpeculationSettings } from "./speculate.ts";

export interface GenerateOptions extends SamplingOptions {
  maxNewTokens: number;
  seed: number;
  stopAtEndOfText: boolean;
  signal?: AbortSignal;
  /**
   * What to do when the sequence fills the model's context. Unset: stop. A number: keep that
   * many of the most recent tokens, drop the rest, and go on. GPT-2's positions are absolute,
   * so the kept tokens are processed again from position 0.
   */
  slideTo?: number;
  /**
   * Time every kernel of one decode pass in this many with GPU timestamp queries, starting
   * with the first decode pass after the engine's options change.
   */
  profileEvery?: number;
  /**
   * Speculative decoding. The drafter is shown every token of the text, prompt included.
   * While settings.enabled is true and the KV cache is in use, a decode step asks it for a
   * draft, and if it has one, checks the whole draft in one pass. The settings are read
   * before every pass, so they can change while text is streaming.
   */
  speculation?: { drafter: Drafter; settings: SpeculationSettings };
  /**
   * Hand a pass over more than one row to the GPU this many kernels at a time; see
   * RunOptions.kernelsPerSubmit. Read before every pass, so it can change while text is
   * streaming. One-row passes and passes carrying a draft are short and are never split.
   */
  manyRowKernelsPerSubmit?: number;
}

export interface GeneratedToken {
  id: number;
  /** Length of the sequence this token was predicted from. */
  seqLen: number;
  /**
   * Wall-clock milliseconds for this token: from starting the pass to holding the sampled
   * id, so it includes the GPU work, the logits readback, and sampling.
   */
  ms: number;
  /**
   * "prefill" for the first token, whose pass processes the whole prompt, and for any later
   * token whose pass had to fill the KV cache again; "decode" for every other token.
   */
  phase: "prefill" | "decode";
  /** Rows the pass processed: the whole sequence without the cache or in a prefill, one in a cached decode step, the draft plus one when the step carries a draft. */
  rows: number;
  /** GPU nanoseconds per kernel, on the passes profileEvery picked. */
  profile?: { name: string; ns: number }[];
  /** With speculative decoding: this token was a draft token the model agreed with. */
  drafted?: boolean;
  /** With speculative decoding: the draft tokens thrown away at this point, where the model chose this token and not the first of them. */
  rejected?: number[];
  /**
   * On the first token each decode pass produced: how many rows the pass had, how many of
   * them were draft tokens, and how many drafts were accepted. The pass's time is this
   * token's ms; the other tokens of the same pass have ms 0.
   */
  pass?: { rows: number; drafted: number; accepted: number };
}

/**
 * Whether a KV cache filled under one set of options can be used as it is under another.
 * The cached keys and values depend on the weights, so not across precisions; beyond
 * rounding, they do not depend on which kernels computed them. A change of the many-row
 * matmul kernel still forces a refill: with the cache on, the prefill is the only pass that
 * kernel takes part in, so refilling is how the change shows.
 */
export function cacheSurvives(before: EngineOptions, after: EngineOptions): boolean {
  return before.kvCache && after.kvCache && before.precision === after.precision && before.matmul === after.matmul;
}

/**
 * Generates one token at a time.
 *
 * Without the KV cache, every step is a full forward pass over the whole sequence so far,
 * so each token costs more than the one before. With it, the first step runs the prompt
 * once and fills the cache, and every later step runs only the newest token.
 *
 * The engine's options may be changed between tokens (engine.setOptions with keepCache).
 * Each step uses the options in force when it starts, and refills the cache with one
 * prefill over the text so far when the cache it has no longer applies.
 *
 * With speculative decoding a decode step can carry draft tokens. The pass runs the last
 * emitted token and the draft after it, each row through the kernels a one-token step
 * uses, and returns every row's logits. Row 0 gives the token the model would emit next;
 * if that is the first draft token, row 1 gives the one after it, and so on. The first
 * disagreement ends it: the model's own token is emitted there and the cache is rolled
 * back to the rows that were kept. Every emitted token is drawn from the same logits and
 * the same position in the random stream as without drafting, so the text is the same.
 */
export async function* generate(engine: Engine, prompt: readonly number[], options: GenerateOptions): AsyncGenerator<GeneratedToken> {
  if (prompt.length === 0) throw new Error("The prompt must contain at least one token");
  const random = seededRandom(options.seed);
  let ids = [...prompt];
  let seen = engine.options;
  // Whether the engine's KV cache holds this sequence up to, and not including, its last token.
  let cacheHolds = false;
  // Decode passes since the options last changed.
  let decodes = 0;
  const speculation = options.speculation;
  for (const token of prompt) speculation?.drafter.observe(token);
  // The last pass that carried a draft, for the draft-length policy.
  let lastDraft: Parameters<typeof nextDraftLength>[1] = null;
  engine.reset();
  for (let n = 0; n < options.maxNewTokens; ) {
    if (ids.length >= engine.maxTokens) {
      if (!options.slideTo) return;
      ids = ids.slice(ids.length - options.slideTo);
      cacheHolds = false;
    }
    if (options.signal?.aborted) return;
    const now = engine.options;
    if (now !== seen) {
      if (!cacheSurvives(seen, now)) cacheHolds = false;
      decodes = 0;
    }
    seen = now;
    if (engine.cachedLength !== ids.length - 1) cacheHolds = false;
    const rows = now.kvCache && cacheHolds ? 1 : ids.length;
    const phase = n === 0 || (now.kvCache && rows > 1) ? "prefill" : "decode";
    let draft: number[] = [];
    if (speculation?.settings.enabled && now.kvCache && cacheHolds) {
      const asked = nextDraftLength(speculation.settings, lastDraft);
      // A pass must not emit a token that generation without drafting would only produce after
      // the context filled and slid, from a different context: so no row past the last position.
      const room = Math.min(asked, options.maxNewTokens - n - 1, engine.maxTokens - 1 - ids.length, MAX_ROWS_WITH_LOGITS - 1);
      if (room > 0) draft = speculation.drafter.propose(room);
      if (draft.length > 0) {
        const start = performance.now();
        const result = await engine.extend([ids[ids.length - 1], ...draft], { everyRow: true });
        // Row r holds the logits after the last emitted token and the first r draft tokens.
        const emitted: number[] = [];
        let accepted = 0;
        for (let row = 0; row <= draft.length; row++) {
          const id = sample(result.rowLogits![row], options, random);
          emitted.push(id);
          if (row === draft.length || id !== draft[row]) break;
          accepted++;
        }
        // The pass cached every row; only the last emitted token's and the accepted drafts' stay.
        engine.rollback(ids.length + accepted);
        lastDraft = { asked, drafted: draft.length, accepted };
        const ms = performance.now() - start;
        for (const [i, id] of emitted.entries()) {
          yield {
            id,
            seqLen: ids.length,
            ms: i === 0 ? ms : 0,
            phase: "decode",
            rows: draft.length + 1,
            drafted: i < accepted ? true : undefined,
            rejected: i === accepted && accepted < draft.length ? draft.slice(accepted) : undefined,
            pass: i === 0 ? { rows: draft.length + 1, drafted: draft.length, accepted } : undefined,
          };
          if (options.stopAtEndOfText && id === END_OF_TEXT) return;
          ids.push(id);
          speculation.drafter.observe(id);
          n++;
        }
        continue;
      }
    }
    const run = { profile: options.profileEvery !== undefined && phase === "decode" && decodes++ % options.profileEvery === 0, kernelsPerSubmit: rows > 1 ? options.manyRowKernelsPerSubmit : undefined };
    const start = performance.now();
    let result;
    if (!now.kvCache) {
      result = await engine.forward(ids, run);
    } else if (cacheHolds) {
      result = await engine.extend([ids[ids.length - 1]], run);
    } else {
      engine.reset();
      result = await engine.extend(ids, run);
      cacheHolds = true;
    }
    const id = sample(result.logits, options, random);
    const ms = performance.now() - start;
    yield { id, seqLen: ids.length, ms, phase, rows, profile: result.profile, pass: phase === "decode" ? { rows, drafted: 0, accepted: 0 } : undefined };
    if (options.stopAtEndOfText && id === END_OF_TEXT) return;
    ids.push(id);
    speculation?.drafter.observe(id);
    n++;
  }
}
