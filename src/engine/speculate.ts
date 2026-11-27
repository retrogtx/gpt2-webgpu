// Speculative decoding without a second model: the pieces that do not touch the GPU.
//
// A drafter guesses the next few tokens cheaply. The model then checks all of them in one
// cached pass (generate.ts), keeps the guesses it would have produced itself, and emits its
// own token at the first one it would not. The output is the same as without drafting; only
// the number of passes changes.

/** Proposes the next few tokens of a text for the model to check. */
export interface Drafter {
  /** Adds one token of the text so far: every prompt token, then every token as it is emitted. */
  observe(token: number): void;
  /** Up to max tokens that may come next. Empty when there is no guess. */
  propose(max: number): number[];
}

export interface NgramDrafterOptions {
  /** The shortest run of the most recent tokens that must have occurred earlier for a draft to be made. */
  minMatch: number;
  /** How far back a match is followed when choosing between earlier occurrences. */
  maxMatch: number;
  /** How many earlier occurrences of the run are looked at, most recent first. */
  candidates: number;
}

export const NGRAM_DEFAULTS: NgramDrafterOptions = { minMatch: 3, maxMatch: 16, candidates: 8 };

/**
 * Drafts by copying. It finds where the text's last few tokens occurred before and proposes
 * the tokens that followed them there. Among the earlier occurrences it takes the one whose
 * preceding tokens agree with the present ones the furthest back, and the most recent of
 * those. The copy may run into the draft itself, so a text repeating with a short period is
 * continued for as many tokens as asked.
 */
export class NgramDrafter implements Drafter {
  private readonly options: NgramDrafterOptions;
  private readonly tokens: number[] = [];
  /** For every run of minMatch tokens seen: the positions just after it, oldest first, at most candidates + 1 of them. */
  private readonly followers = new Map<string, number[]>();

  constructor(options: NgramDrafterOptions = NGRAM_DEFAULTS) {
    if (options.minMatch < 1 || options.maxMatch < options.minMatch || options.candidates < 1) throw new Error("Bad n-gram drafter options");
    this.options = options;
  }

  private key(end: number): string {
    return this.tokens.slice(end - this.options.minMatch, end).join(",");
  }

  observe(token: number): void {
    this.tokens.push(token);
    const end = this.tokens.length;
    if (end < this.options.minMatch) return;
    const key = this.key(end);
    const ends = this.followers.get(key);
    if (!ends) this.followers.set(key, [end]);
    else {
      ends.push(end);
      // One more than candidates is kept, because the newest entry is the present position itself.
      if (ends.length > this.options.candidates + 1) ends.shift();
    }
  }

  propose(max: number): number[] {
    const { tokens } = this;
    const now = tokens.length;
    if (max < 1 || now < this.options.minMatch) return [];
    const ends = this.followers.get(this.key(now));
    if (!ends) return [];
    let best = -1;
    let bestLength = 0;
    for (let c = ends.length - 1; c >= 0; c--) {
      const end = ends[c];
      if (end === now) continue;
      let length = this.options.minMatch;
      while (length < this.options.maxMatch && end - length > 0 && tokens[end - 1 - length] === tokens[now - 1 - length]) length++;
      if (length > bestLength) {
        best = end;
        bestLength = length;
      }
    }
    if (best === -1) return [];
    const draft: number[] = [];
    for (let i = 0; i < max; i++) draft.push(best + i < now ? tokens[best + i] : draft[best + i - now]);
    return draft;
  }
}

export interface SpeculationSettings {
  /** Read before every pass, so it can be switched while text is streaming. */
  enabled: boolean;
  /** The most draft tokens one pass checks. */
  maxDraft: number;
  /**
   * How the draft length follows the drafter's record. "fixed": always maxDraft. "adaptive":
   * start at minDraft, double after a pass in which every draft was accepted, and go back to
   * minDraft after one in which a draft was rejected.
   */
  policy: "fixed" | "adaptive";
  /** Where the adaptive policy starts and returns to. */
  minDraft: number;
}

export const SPECULATION_DEFAULTS: SpeculationSettings = { enabled: true, maxDraft: 16, policy: "adaptive", minDraft: 1 };

/** The draft length for the next pass, given the last pass that had a draft. */
export function nextDraftLength(settings: SpeculationSettings, last: { asked: number; drafted: number; accepted: number } | null): number {
  if (settings.policy === "fixed") return settings.maxDraft;
  const floor = Math.min(settings.minDraft, settings.maxDraft);
  if (!last || last.accepted < last.drafted) return floor;
  return Math.min(settings.maxDraft, Math.max(floor, last.asked * 2));
}

export interface PassRecord {
  /** Rows the pass processed: 1 for an ordinary step, the draft length plus one otherwise. */
  rows: number;
  drafted: number;
  accepted: number;
}

/**
 * What speculative decoding would do on a text whose tokens are already known, pass by pass.
 * Because the loop emits exactly the tokens generation without drafting emits, replaying a
 * recorded run gives the same passes as running it, without the GPU: this is how the
 * drafter's settings are tuned, and the benchmark checks a real run against it. The text
 * has to fit the model's context: a run that slid its context is not replayed by this.
 */
export function replay(tokens: readonly number[], promptLength: number, settings: SpeculationSettings, drafter: Drafter): PassRecord[] {
  for (const token of tokens.slice(0, promptLength)) drafter.observe(token);
  const passes: PassRecord[] = [];
  let last: Parameters<typeof nextDraftLength>[1] = null;
  // The first generated token comes from the prefill, which is not a decode pass.
  let at = promptLength;
  if (at < tokens.length) drafter.observe(tokens[at++]);
  while (at < tokens.length) {
    const asked = nextDraftLength(settings, last);
    const room = Math.min(asked, tokens.length - at - 1);
    const draft = room > 0 ? drafter.propose(room) : [];
    let accepted = 0;
    while (accepted < draft.length && draft[accepted] === tokens[at + accepted]) accepted++;
    passes.push({ rows: draft.length + 1, drafted: draft.length, accepted });
    if (draft.length > 0) last = { asked, drafted: draft.length, accepted };
    for (let i = 0; i <= accepted && at < tokens.length; i++) drafter.observe(tokens[at++]);
  }
  return passes;
}
