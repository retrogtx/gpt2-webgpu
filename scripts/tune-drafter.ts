// Tunes the n-gram drafter and the draft-length policy without the GPU.
//   pnpm tune [--passes file] [--runs file] [--precision fp32] [--cached 128]
//
// Speculative decoding emits the tokens generation without it emits, so what it would have
// done on a recorded run follows from the tokens alone (replay in src/engine/speculate.ts),
// and what that would have cost follows from the measured time of a pass by its row count
// (pnpm bench --mode passes). This prints the predicted speedup of each setting on each
// workload recorded by pnpm bench --mode speculate.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { passTime } from "../src/bench/cost-model.ts";
import { NgramDrafter, replay, type NgramDrafterOptions, type SpeculationSettings } from "../src/engine/speculate.ts";

const root = join(import.meta.dirname, "..");
const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const precision = arg("precision", "fp32");
const cached = Number(arg("cached", "128"));
const passes = JSON.parse(readFileSync(arg("passes", join(root, "docs/stage5/passes-headless.json")), "utf8"));
const runs = JSON.parse(readFileSync(arg("runs", join(root, "docs/stage5/speculate-headless.json")), "utf8"));

const measured: { rows: number; ms: number }[] = passes.summary.rows.filter((row: { precision: string; cacheLength: number }) => row.precision === precision && row.cacheLength === cached).map((row: { rows: number; cells: { ms: number }[] }) => ({ rows: row.rows, ms: row.cells[0].ms }));
if (measured.length === 0) throw new Error("No verify pass times for " + precision + " at " + cached + " cached positions");
const one = passTime(measured, 1);
console.log("Pass times, " + precision + ", " + cached + " positions cached, ms by rows: " + measured.map((m) => m.rows + ": " + m.ms.toFixed(2)).join(", "));

const workloads: { workload: string; promptTokens: number; ids: number[]; precision: string }[] = runs.results.filter((x: { precision: string }) => x.precision === runs.results[0].precision);
const pad = (value: string | number, width: number) => String(value).padStart(width);

/** Predicted decode speed with a setting, as a multiple of one-token passes, and the passes behind it. */
function predict(w: (typeof workloads)[number], drafter: NgramDrafterOptions, settings: SpeculationSettings) {
  const record = replay(w.ids, w.promptTokens, settings, new NgramDrafter(drafter));
  const tokens = w.ids.length - w.promptTokens - 1;
  const ms = record.reduce((total, pass) => total + passTime(measured, pass.rows), 0);
  const drafted = record.reduce((total, pass) => total + pass.drafted, 0);
  const accepted = record.reduce((total, pass) => total + pass.accepted, 0);
  return { speedup: (tokens * one) / ms, passes: record.length, drafted, accepted };
}

/** The best any draft-length policy could do with this drafter: each pass drafts exactly the tokens that will be accepted. */
function oracle(w: (typeof workloads)[number], drafter: NgramDrafterOptions, longest: number) {
  const d = new NgramDrafter(drafter);
  for (const token of w.ids.slice(0, w.promptTokens + 1)) d.observe(token);
  let at = w.promptTokens + 1;
  let ms = 0;
  while (at < w.ids.length) {
    const draft = d.propose(Math.min(longest, w.ids.length - at - 1));
    let accepted = 0;
    while (accepted < draft.length && draft[accepted] === w.ids[at + accepted]) accepted++;
    ms += passTime(measured, accepted + 1);
    for (let i = 0; i <= accepted; i++) d.observe(w.ids[at++]);
  }
  return ((w.ids.length - w.promptTokens - 1) * one) / ms;
}

const policies: { name: string; settings: SpeculationSettings }[] = [
  ...[1, 2, 3, 4, 6, 8, 12, 16].map((k) => ({ name: "fixed " + k, settings: { enabled: true, policy: "fixed" as const, maxDraft: k, minDraft: k } })),
  ...[
    [1, 4], [1, 8], [1, 16], [2, 4], [2, 8], [2, 16], [4, 8], [4, 16],
  ].map(([from, to]) => ({ name: "adaptive " + from + ".." + to, settings: { enabled: true, policy: "adaptive" as const, minDraft: from, maxDraft: to } })),
];
const header = "policy".padEnd(16) + workloads.map((w) => pad(w.workload, 14)).join("") + pad("geo. mean", 12);
const geoMean = (values: number[]) => Math.exp(values.reduce((total, v) => total + Math.log(v), 0) / values.length);

for (const minMatch of [1, 2, 3, 4]) {
  for (const candidates of [1, 8]) {
    const drafter: NgramDrafterOptions = { minMatch, maxMatch: 16, candidates };
    console.log("\nShortest match " + minMatch + " tokens, " + (candidates === 1 ? "the most recent earlier occurrence" : "the longest match among the " + candidates + " most recent occurrences") + ". Predicted speedup (accepted/drafted):");
    console.log(header);
    for (const policy of policies) {
      const cells = workloads.map((w) => predict(w, drafter, policy.settings));
      console.log(policy.name.padEnd(16) + cells.map((c) => pad(c.speedup.toFixed(2) + "x " + c.accepted + "/" + c.drafted, 14)).join("") + pad(geoMean(cells.map((c) => c.speedup)).toFixed(3) + "x", 12));
    }
    const best = workloads.map((w) => oracle(w, drafter, 16));
    console.log("oracle, to 16".padEnd(16) + best.map((s) => pad(s.toFixed(2) + "x", 14)).join("") + pad(geoMean(best).toFixed(3) + "x", 12));
  }
}
console.log("\noracle: each pass drafts exactly the tokens that will be accepted, which no policy can know; it bounds what choosing the draft length better could add.");
