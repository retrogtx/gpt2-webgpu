import { isMatmul, matmulWeightBytes, MEASURED_PEAK_GB_PER_SEC, QUOTED_PEAK_GB_PER_SEC, weightBytesPerToken } from "../engine/bandwidth.ts";
import { BASELINE_OPTIONS, DEMO_KERNELS_PER_SUBMIT, Engine, QUANTIZED_KERNELS, type EngineOptions } from "../engine/engine.ts";
import { generate, type GenerateOptions } from "../engine/generate.ts";
import type { MatmulName } from "../engine/matmul.ts";
import { NgramDrafter, SPECULATION_DEFAULTS, type SpeculationSettings } from "../engine/speculate.ts";
import { describeAdapter, requestGpu, WebGpuUnavailable } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import type { Precision } from "../model/quantize.ts";
import { decode, encode, END_OF_TEXT } from "../tokenizer.ts";
import { drawChart, formatRate, median, type Run } from "./chart.ts";
import { gpuPanel } from "./gpu-panel.ts";
import { describeChange, describeOptions, EVERYTHING_ON, same } from "./narration.ts";
import { createTour, type Generation, type Live, type RunSettings } from "./tour.ts";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $<HTMLSpanElement>("status");
const output = $<HTMLDivElement>("output");
const generateButton = $<HTMLButtonElement>("generate");
const stopButton = $<HTMLButtonElement>("stop");
const input = (id: string) => $<HTMLInputElement>(id);
const number = (id: string) => Number(input(id).value);

// The choices this page offers. The engine has more (split-transposed, int8-tensor); the Benchmark page uses those.
const MATMUL_CHOICES: MatmulName[] = ["naive", "tiled", "blocked"];
const MATVEC_CHOICES: MatmulName[] = ["naive", "split"];
const PRECISION_CHOICES: Precision[] = ["fp32", "fp16", "int8", "int8-mixed"];
const PRECISION_HINTS: Record<string, string> = {
  fp32: "As trained: 498 MB on the GPU, and every token reads nearly all of it.",
  fp16: "Half the bytes: 251 MB. Picks the same next token as fp32 at 99.8% of positions.",
  int8: "A quarter of the bytes: 128 MB, one scale per row. Same next token as fp32 at 85.6% of positions.",
  "int8-mixed": "int8 block matrices, fp16 token table: 166 MB. Same next token as fp32 at 98.0% of positions.",
};
const PRECISION_NOTES: Record<string, string> = {
  fp32: "498 MB on the GPU, as trained",
  fp16: "251 MB · same next token 99.8%",
  int8: "128 MB · same next token 85.6%",
  "int8-mixed": "166 MB · same next token 98.0%",
};
// The step of the journey each engine option belongs to.
const STEP_IDS: Record<keyof EngineOptions, string> = { kvCache: "step-kv", logits: "step-kv", matmul: "step-matmul", matvec: "step-matmul", others: "step-others", precision: "step-precision" };
const NEEDS_FAST_MATMULS = "fp16 and int8 weights are read only by the blocked and split matmuls. Choose blocked for the prompt and split for each new token first.";
const GAUGE_MAX = 300; // GB/s at the right end of the bar
const GAUGE_EASE_MS = 2500; // how long after a switch the bar eases to each new value
const PROFILE_EVERY = 8;
const SLIDE_TO = 256;
const SLOW_PASS_MS = 150; // a pass at least this long shows the sweeping line and, over many rows, is handed to the GPU in pieces
const COARSE_PROFILES = 24; // timed tokens averaged when Chrome coarsens GPU timestamps
const REJECTED_SHOWN_MS = 800; // how long a rejected draft stays in the text before it gives way
const REJECTED_SHOWN_CHARS = 24; // and how much of a long one is shown
const RECENT_PASSES = 256; // decode passes the speculative-decoding numbers look back over
const BEFORE_SAMPLES = 30; // the three seconds before a switch that the before and after figures compare with
const SPECULATE_HINT = "Guess the next tokens by copying what followed the same words earlier in the text, and check the whole guess in one pass. The text does not change; the number of passes does. Accepted drafts are tinted (white space alone is left plain); a rejected draft is struck through for a moment, and the model's own token after it is underlined.";
const SPECULATE_NEEDS_CACHE = "Needs the KV cache: a draft is checked by one cached pass. Turn the KV cache on first.";
const LOOKS_LIKE_CODE = /(^|\n)[ \t]*(def |class |import |function |const |let |var |#include |public |return )|[{};]\s*(\n|$)/;

/** Replays the element's .changed animation; reading offsetWidth forces the reflow that lets it restart. */
function flash(element: Element) {
  element.classList.remove("changed");
  void (element as HTMLElement).offsetWidth;
  element.classList.add("changed");
}

// The one line of narration. A new line drops the before and after figures of the last switch until the next switch.
let showFigures = false;
function narrate(step: string, text: string, keepFigures = false) {
  $("narration-step").textContent = step;
  $("narration").className = "";
  $("narration").textContent = text;
  if (!keepFigures) {
    $("narration-delta").textContent = "";
    showFigures = false;
  }
  flash($("narration-box"));
}

function setStatus(short: string, full = short) {
  status.className = "status";
  status.textContent = short;
  $("status-full").textContent = full;
}

function fail(error: unknown) {
  const message = (error instanceof WebGpuUnavailable ? "WebGPU is not available. " : "") + (error instanceof Error ? error.message : String(error));
  status.className = "status error";
  status.textContent = "Stopped on an error";
  $("status-full").textContent = message;
  $("narration-step").textContent = "Something went wrong";
  $("narration-delta").textContent = "";
  $("narration").className = "error";
  $("narration").textContent = message;
  console.error(error);
}

const quantizedAllowed = (o: EngineOptions) => QUANTIZED_KERNELS.includes(o.matmul) && QUANTIZED_KERNELS.includes(o.matvec);

/** Tokens finished per second over the last second, and over at least the last four tokens. */
function rollingRate(stamps: number[], now: number): number | null {
  let first = stamps.length - 1;
  while (first > 0 && (stamps[first - 1] >= now - 1000 || stamps.length - first < 5)) first--;
  const count = stamps.length - 1 - first;
  return count > 0 ? (count * 1000) / (stamps[stamps.length - 1] - stamps[first]) : null;
}

async function main() {
  const { device, report } = await requestGpu();
  $("gpu").innerHTML = gpuPanel(report);
  device.lost.then((info) => fail(new Error("The GPU device was lost: " + info.message)));
  device.addEventListener("uncapturederror", (event) => fail(new Error(event.error.message)));

  const weights = await loadModel(device, undefined, (received, total) => {
    setStatus("Loading weights: " + (received / 1e6).toFixed(0) + " of " + (total / 1e6).toFixed(0) + " MB");
  });
  const engine = await Engine.create(device, weights, BASELINE_OPTIONS);
  // A switch during generation has to cost nothing, so every precision's weights stay on the
  // GPU and every pipeline is compiled and run once before the first prompt.
  engine.retainQuantized = true;
  const settings: EngineOptions[] = [];
  for (const matmul of MATMUL_CHOICES) for (const matvec of MATVEC_CHOICES) for (const others of ["naive", "fast"] as const) settings.push({ ...BASELINE_OPTIONS, matmul, matvec, others });
  for (const precision of PRECISION_CHOICES.slice(1)) for (const others of ["naive", "fast"] as const) settings.push({ ...EVERYTHING_ON, others, precision });
  narrate("GPT-2 small · 124 million parameters · hand-written WebGPU shaders", "Preparing every kernel and every precision, so that each switch is instant.");
  for (const [i, options] of settings.entries()) {
    setStatus("Preparing kernels: " + (i + 1) + " of " + settings.length, "Preparing every kernel and every precision so switches are instant: " + (i + 1) + " of " + settings.length + (options.precision === "fp32" ? "" : " (" + options.precision + " weights)"));
    await engine.setOptions(options);
    await engine.forward([0, 0]);
    await engine.forward([0]);
    await engine.extend([0, 0]);
    await engine.extend([0]);
  }
  await engine.setOptions(BASELINE_OPTIONS);
  const canProfile = device.features.has("timestamp-query");

  // wanted is what the controls show; while text is streaming it is applied after the token in flight.
  let wanted: EngineOptions = { ...BASELINE_OPTIONS };
  let wantedSpeculate = false;
  let pending: { options: EngineOptions; speculate: boolean; keep: boolean } | null = null;
  // What generation reads before every decode pass; enabled follows the switch once the token in flight is done.
  const speculation: SpeculationSettings = { ...SPECULATION_DEFAULTS, enabled: false };
  const takePending = () => {
    const next = pending;
    pending = null;
    return next;
  };
  let running = false;
  let touring = false;
  let note = "";
  let speculateNote = "";
  const segmented = (id: string, choices: string[], pick: (value: string) => void) => {
    for (const value of choices) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = value;
      button.dataset.value = value;
      button.setAttribute("role", "radio");
      if (value === choices[0]) button.className = "baseline";
      button.addEventListener("click", () => pick(value));
      $(id).append(button);
    }
  };
  const showControls = () => {
    input("kv-cache").checked = wanted.kvCache;
    input("logits-last").checked = wanted.logits === "last";
    input("others").checked = wanted.others === "fast";
    for (const [id, value] of [["matmul", wanted.matmul], ["matvec", wanted.matvec], ["precision", wanted.precision]]) {
      for (const button of $(id).querySelectorAll("button")) button.setAttribute("aria-checked", String(button.dataset.value === value));
    }
    const allowed = quantizedAllowed(wanted);
    for (const button of $("precision").querySelectorAll("button")) button.disabled = !allowed && button.dataset.value !== "fp32";
    $("precision-hint").textContent = note || (allowed ? PRECISION_HINTS[wanted.precision] : NEEDS_FAST_MATMULS);
    $("precision-note").textContent = allowed ? PRECISION_NOTES[wanted.precision] : "fp16 and int8 need blocked and split";
    input("speculate").checked = wantedSpeculate;
    input("speculate").disabled = !wanted.kvCache;
    $("speculate-hint").textContent = speculateNote || (wanted.kvCache ? SPECULATE_HINT : SPECULATE_NEEDS_CACHE);
    $("speculate-note").textContent = wanted.kvCache ? "Check a whole guess in one pass" : "Needs the KV cache";
    $("legend").hidden = !wantedSpeculate;
    // A step of the journey reads as taken once anything in it has left the baseline.
    $("step-kv").classList.toggle("on", wanted.kvCache || wanted.logits === "last");
    $("step-matmul").classList.toggle("on", wanted.matmul !== "naive" || wanted.matvec !== "naive");
    $("step-others").classList.toggle("on", wanted.others === "fast");
    $("step-precision").classList.toggle("on", wanted.precision !== "fp32");
    $("step-speculate").classList.toggle("on", wantedSpeculate);
  };
  // quiet: the tour narrates in its own words. keep: the before and after figures stay measured from the switch before this one.
  const choose = (change: Partial<EngineOptions>, speculate = wantedSpeculate, how: { quiet?: boolean; keep?: boolean } = {}) => {
    const next = { ...wanted, ...change };
    const line = describeChange(wanted, next, wantedSpeculate, speculate);
    note = "";
    speculateNote = "";
    if (speculate && !next.kvCache) {
      // Drafts are checked by a cached pass, so without the cache the switch goes back off and the page says so.
      if (wantedSpeculate) speculateNote = "Speculative decoding is off again: it needs the KV cache.";
      speculate = false;
    }
    if (speculate !== wantedSpeculate) flash($("step-speculate"));
    if (next.precision !== "fp32" && !quantizedAllowed(next)) {
      // The engine reads quantized weights only with the blocked and split matmuls, so the weights go back to fp32 and the page says so.
      note = "Weights are back to fp32: " + next.precision + " weights are read only by the blocked and split matmuls.";
      next.precision = "fp32";
    }
    // The steps whose setting changed light up for a moment, so a viewer sees what was flipped.
    const lit = new Set<string>();
    for (const [key, id] of Object.entries(STEP_IDS)) if (next[key as keyof EngineOptions] !== wanted[key as keyof EngineOptions]) lit.add(id);
    for (const id of lit) flash($(id));
    wantedSpeculate = speculate;
    wanted = next;
    showControls();
    if (line && !how.quiet) narrate(line.step, line.text + (note ? " " + note : "") + (speculateNote ? " " + speculateNote : ""));
    if (running) pending = { options: wanted, speculate: wantedSpeculate, keep: (how.keep ?? false) && (pending?.keep ?? true) };
  };
  segmented("matmul", MATMUL_CHOICES, (value) => choose({ matmul: value as MatmulName }));
  segmented("matvec", MATVEC_CHOICES, (value) => choose({ matvec: value as MatmulName }));
  segmented("precision", PRECISION_CHOICES, (value) => choose({ precision: value as Precision }));
  $("kv-cache").addEventListener("change", (event) => choose({ kvCache: (event.target as HTMLInputElement).checked }));
  $("logits-last").addEventListener("change", (event) => choose({ logits: (event.target as HTMLInputElement).checked ? "last" : "all" }));
  $("others").addEventListener("change", (event) => choose({ others: (event.target as HTMLInputElement).checked ? "fast" : "naive" }));
  $("speculate").addEventListener("change", (event) => choose({}, (event.target as HTMLInputElement).checked));
  $("preset-baseline").addEventListener("click", () => choose(BASELINE_OPTIONS, false));
  $("preset-all").addEventListener("click", () => choose(EVERYTHING_ON, true));
  showControls();

  // The gauge's fixed parts.
  $("mark-measured").style.left = (MEASURED_PEAK_GB_PER_SEC / GAUGE_MAX) * 100 + "%";
  $("mark-measured").firstElementChild!.textContent = "this GPU's peak, " + MEASURED_PEAK_GB_PER_SEC + " GB/s";
  $("gauge-marks").textContent = "The mark on the bar is " + MEASURED_PEAK_GB_PER_SEC + " GB/s: the fastest this GPU was measured to read memory. Apple's figure for this chip is " + QUOTED_PEAK_GB_PER_SEC + " GB/s, quoted, not verified. The bar ends at " + GAUGE_MAX + ". After a change of weight precision the pale part of the bar is where it stood before the change.";
  $("gauge-definition").textContent = canProfile
    ? "GB/s = bytes of weights the matmuls read for one token (each matrix once, at the current precision) ÷ the GPU time those matmuls took, timed on one token in " + PROFILE_EVERY + "."
    : "This browser has no GPU timestamp queries, so the bar is the weights one token reads times tokens per second: the whole token, not the matmuls alone.";
  if (!canProfile) $("gauge-title").textContent = "Memory bandwidth, over the whole token";
  const chart = $<HTMLCanvasElement>("chart");
  drawChart(chart, null);
  window.addEventListener("resize", () => drawChart(chart, run));

  let run: Run | null = null;
  // The last numbers worked out for the page, kept for the drawer and for the tour.
  const live: Live = { rate: null, typical: null, gauge: null, share: null, whole: null, megabytes: matmulWeightBytes(engine) / 1e6, drafting: false, drafted: 0, accepted: 0, perPass: null, speedup: null, oneRow: null };
  let shownRate: number | null = null;
  let easeFrom = 0;
  let chipFor = -1;
  let drawerOpen = false;

  // Everything the drawer shows of a run. Skipped while the drawer is closed.
  const showDrawer = () => {
    if (!run) return;
    if (run.prefill) {
      $("prefill").textContent = run.prefill.ms.toFixed(0) + " ms";
      $("prefill-label").textContent = "last prefill: " + run.prefill.rows + " tokens in one pass, " + (run.prefill.ms / run.prefill.rows).toFixed(2) + " ms each";
    }
    $("decode-rate").textContent = run.decodeMs > 0 ? (run.decodeTokens / (run.decodeMs / 1000)).toFixed(1) : "–";
    $("count").textContent = String(run.generated);
    $("count-label").textContent = "tokens generated; " + run.context + " of " + engine.maxTokens + " in context";
    const { drafting, drafted, accepted, perPass, speedup, oneRow, gauge, whole } = live;
    $("spec-accept").textContent = drafting && drafted > 0 ? ((accepted / drafted) * 100).toFixed(0) + "%" : "–";
    $("spec-accept-label").textContent = !drafting ? "draft tokens accepted (speculative decoding is off)" : drafted > 0 ? "of draft tokens accepted: " + accepted + " of the last " + drafted : "no drafts yet: nothing in the text has repeated";
    $("spec-per-pass").textContent = drafting && perPass !== null ? perPass.toFixed(2) : "–";
    $("spec-speedup").textContent = speedup === null ? "–" : speedup.toFixed(2) + "×";
    $("spec-speedup-label").textContent = speedup === null || oneRow === null ? "against one token per pass" : "against one token per pass, which runs at " + (1000 / oneRow).toFixed(0) + " tokens/sec here";
    $("gauge-value-full").textContent = gauge === null ? "–" : gauge.toFixed(gauge < 10 ? 1 : 0) + " GB/s";
    $("gauge-share-full").textContent = gauge === null ? "of weights read by the matmuls" : ((gauge / MEASURED_PEAK_GB_PER_SEC) * 100).toFixed(0) + "% of the measured peak" + (whole === null || !canProfile ? "" : "; " + whole.toFixed(whole < 10 ? 1 : 0) + " GB/s when the same bytes are divided by the whole token's time");
    const o = engine.options;
    const share = gauge === null ? "" : ((gauge / MEASURED_PEAK_GB_PER_SEC) * 100).toFixed(0) + "%";
    const megabytes = live.megabytes.toFixed(0) + " MB";
    $("gauge-caption").textContent = drafting && perPass !== null && perPass > 1.05
      ? "Speculative decoding: " + perPass.toFixed(2) + " tokens per pass. Each draft token is one more row through the same kernels, so drafts have to be right often enough to pay. The bar is measured on the one-token passes."
      : !o.kvCache
      ? "No cache: every token reruns the whole text. The matmuls are busy with the arithmetic for every row, and memory is barely used."
      : o.matvec === "naive"
        ? "One GPU thread per output walks a whole row of weights alone, so most of the GPU waits. The matmuls use " + (share || "little") + " of the memory bandwidth."
        : o.precision !== "fp32"
          ? "Fewer bytes per token (" + megabytes + "), so tokens/sec went up, but GB/s went down: the matmuls no longer wait for memory. They are busy turning each stored weight into a number."
          : o.others === "naive"
            ? "The matmuls now read the weights at " + (share || "most") + " of the peak. Most of each token is layernorm and attention, still on their slow kernels."
            : "Decode is memory-bound: every token reads " + megabytes + " of weights, and the matmuls read them at " + (share || "most") + " of the fastest this GPU can.";
    if (run.coarseTimestamps && canProfile) $("gauge-definition").textContent = "GB/s = bytes of weights the matmuls read for one token ÷ the GPU time those matmuls took. Chrome coarsens GPU timestamps unless started with --enable-webgpu-developer-features, so this is an average over " + COARSE_PROFILES + " timed tokens.";
  };

  const showLive = (now: number, withChart: boolean, last = false) => {
    if (!run) return;
    const rate = rollingRate(run.stamps, now);
    live.rate = rate;
    if (rate !== null) {
      run.samples.push({ t: (now - run.startedAt) / 1000, rate });
      // The large number eases toward each new measurement, so a jump reads as a climb.
      shownRate = shownRate === null || last ? rate : shownRate + (rate - shownRate) * 0.45;
      if (Math.abs(shownRate - rate) < rate * 0.012) shownRate = rate;
      $("rate").textContent = formatRate(shownRate);
      $("rate").classList.remove("idle");
    }
    $("s-prefill").textContent = run.prefill ? run.prefill.ms.toFixed(0) + " ms" : "–";
    $("s-average").textContent = run.decodeMs > 0 ? formatRate(run.decodeTokens / (run.decodeMs / 1000)) : "–";
    $("s-context").textContent = run.context.toLocaleString("en-US") + " / " + engine.maxTokens.toLocaleString("en-US");

    // Speculative decoding: over the recent passes since the last switch.
    const drafting = speculation.enabled;
    const passes = run.passes;
    const drafted = passes.reduce((total, pass) => total + pass.drafted, 0);
    const accepted = passes.reduce((total, pass) => total + pass.accepted, 0);
    const perPass = passes.length ? (accepted + passes.length) / passes.length : null;
    // The mean, as the rate with drafts is tokens over the sum of pass times, slow passes included.
    const oneRow = run.oneRowMs.length ? run.oneRowMs.reduce((total, ms) => total + ms, 0) / run.oneRowMs.length : null;
    const passMs = passes.reduce((total, pass) => total + pass.ms, 0);
    const speedup = drafting && oneRow !== null && passMs > 0 ? ((accepted + passes.length) / passMs) * oneRow : null;
    $("stats").hidden = drafting;
    $("stats-spec").hidden = !drafting;
    $("s-accept").textContent = drafting && drafted > 0 ? ((accepted / drafted) * 100).toFixed(0) + "%" : "–";
    $("s-per-pass").textContent = drafting && perPass !== null ? perPass.toFixed(2) : "–";
    $("s-speedup").textContent = speedup === null ? "–" : speedup.toFixed(2) + "×";

    // With drafts a pass runs several rows, so the whole-token figure is taken from the one-token passes.
    const whole = drafting ? (oneRow === null ? null : (weightBytesPerToken(engine) * (1000 / oneRow)) / 1e9) : rate === null ? null : (weightBytesPerToken(engine) * rate) / 1e9;
    const recent = run.matmulMs.slice(run.coarseTimestamps ? -COARSE_PROFILES : -6);
    const matmuls = recent.length ? matmulWeightBytes(engine) / (recent.reduce((a, b) => a + b, 0) / recent.length) / 1e6 : null;
    const gauge = canProfile ? matmuls : whole;
    $("gauge-value").textContent = gauge === null ? "–" : gauge.toFixed(gauge < 10 ? 1 : 0) + " GB/s";
    $("gauge-share").textContent = gauge === null ? "" : ((gauge / MEASURED_PEAK_GB_PER_SEC) * 100).toFixed(0) + "% of this GPU's peak";
    // The bar eases for a moment after a switch, when it has somewhere to go. Easing every small change would keep the compositor drawing 60 frames a second.
    $("gauge-fill").classList.toggle("eased", now - easeFrom < GAUGE_EASE_MS);
    $("gauge-fill").style.transform = "scaleX(" + Math.min(1, (gauge ?? 0) / GAUGE_MAX).toFixed(4) + ")";
    // After a change of weight precision the bar keeps a pale trace of where it stood, and the line under it says what a token read before.
    const was = run.before && run.before.gauge !== null ? run.before : null;
    $("gauge-ghost").style.transform = "scaleX(" + Math.min(1, (was?.gauge ?? 0) / GAUGE_MAX).toFixed(4) + ")";
    const megabytes = matmulWeightBytes(engine) / 1e6;
    const bytes = megabytes.toFixed(0) + " MB of weights read per token" + (was && was.megabytes !== null && was.megabytes.toFixed(0) !== megabytes.toFixed(0) ? ", was " + was.megabytes.toFixed(0) : "");
    if ($("gauge-bytes").textContent !== bytes) {
      $("gauge-bytes").textContent = bytes;
      flash($("gauge-bytes"));
    }
    Object.assign(live, { gauge, share: gauge === null ? null : gauge / MEASURED_PEAK_GB_PER_SEC, whole, megabytes: matmulWeightBytes(engine) / 1e6, drafting, drafted, accepted, perPass, speedup, oneRow });

    // Before and after the last switch: the typical speed since it against the three seconds before it.
    const from = run.marks.length ? run.marks[run.marks.length - 1].t : 0;
    const since = run.samples.filter((sample) => sample.t >= from).map((sample) => sample.rate);
    live.typical = median(since);
    const delta = $("delta");
    if (run.before && run.before.rate !== null && live.typical !== null && since.length >= 5) {
      const ratio = live.typical / run.before.rate;
      delta.textContent = ratio >= 1.05 ? (ratio >= 10 ? ratio.toFixed(0) : ratio.toFixed(1)) + "× faster" : ratio <= 0.95 ? (1 / ratio >= 10 ? (1 / ratio).toFixed(0) : (1 / ratio).toFixed(1)) + "× slower" : "no faster";
      delta.classList.toggle("flat", ratio < 1.05);
      if (chipFor !== run.marks.length) {
        chipFor = run.marks.length;
        delta.hidden = false;
        flash(delta);
      }
      if (showFigures) {
        const g = run.before.gauge;
        $("narration-delta").textContent = formatRate(run.before.rate) + " → " + formatRate(live.typical) + " tokens/sec" + (g === null || gauge === null ? "" : "   ·   " + g.toFixed(0) + " → " + gauge.toFixed(0) + " GB/s");
      }
    } else if (chipFor !== run.marks.length) {
      delta.hidden = true;
    }
    if (drawerOpen || last) showDrawer();
    if (withChart) drawChart(chart, run);
  };

  const setDrawer = (open: boolean) => {
    drawerOpen = open;
    $("details").classList.toggle("shown", open);
    $("scrim").classList.toggle("shown", open);
    $("details").toggleAttribute("inert", !open);
    $("details-open").setAttribute("aria-expanded", String(open));
    if (open) showDrawer();
  };
  $("details-open").addEventListener("click", () => setDrawer(!drawerOpen));
  $("details-close").addEventListener("click", () => setDrawer(false));
  $("scrim").addEventListener("click", () => setDrawer(false));

  // Finished runs, in the order of the list in the drawer, so a run can be compared with an earlier one of the same prompt and settings.
  const finished: { key: string; ids: number[] }[] = [];
  const generations: Generation[] = [];
  let abort: AbortController | null = null;
  let finishedRun: Promise<void> = Promise.resolve();
  stopButton.addEventListener("click", () => abort?.abort());
  const generateText = async () => {
    const promptText = $<HTMLTextAreaElement>("prompt").value;
    const prompt = encode(promptText);
    if (prompt.length === 0) return fail(new Error("Type a prompt first."));
    if (prompt.length >= engine.maxTokens) return fail(new Error("The prompt is " + prompt.length + " tokens; the model holds " + engine.maxTokens + "."));
    const stopping = new AbortController();
    abort = stopping;
    let timer: ReturnType<typeof setInterval> | undefined;
    let sweep: Animation | undefined;
    generateButton.disabled = true;
    stopButton.disabled = false;
    try {
      await engine.setOptions(wanted);
      pending = null;
      speculation.enabled = wantedSpeculate;
      running = true;
      const started = engine.options;
      const startedSpeculating = speculation.enabled;
      const switches: string[] = [];
      setStatus("Generating · " + prompt.length + "-token prompt", "Generating; the prompt is " + prompt.length + " tokens. Flip any switch while the text streams.");
      if (!touring) {
        narrate(
          same(started, BASELINE_OPTIONS) && !startedSpeculating ? "The naive baseline" : same(started, EVERYTHING_ON) && startedSpeculating ? "Everything on" : "Generating",
          (same(started, BASELINE_OPTIONS) && !startedSpeculating ? "The naive version: to write one more token, it reruns the whole text. " : "") + "Flip any step below while the text streams, and watch the number.",
        );
      }
      const code = LOOKS_LIKE_CODE.test(promptText);
      output.classList.toggle("code", code);
      output.replaceChildren();
      // The end of the prompt, in grey, ahead of what the model writes.
      const tail = code ? promptText.slice(-200).replace(/^[^\n]*\n/, "") : promptText.slice(-150).replace(/^\S*\s/, "… ");
      const lead = () => {
        const span = document.createElement("span");
        span.className = "lead";
        span.textContent = tail;
        return span;
      };
      output.append(lead());
      const ids: number[] = [];
      const fresh: number[] = [];
      // Everything this page has written; the tour builds the transcript scripts/record.ts saves from it.
      generations.push({ prompt: input("prompt").value, ids, fresh });
      // Tokens wait here until the next tick, and a character split across tokens waits for its last one.
      let waiting: Node[] = [];
      let partial: number[] = [];
      let switched = false;
      const current: Run = { startedAt: performance.now(), stamps: [], samples: [], marks: [], before: null, matmulMs: [], coarseTimestamps: false, decodeTokens: 0, decodeMs: 0, generated: 0, context: prompt.length, prefill: null, passes: [], oneRowMs: [], speculation: { passes: 0, tokens: 0, drafted: 0, accepted: 0 }, ids };
      // Rejected drafts on the page, oldest first, each removed once it has been shown for REJECTED_SHOWN_MS.
      const rejected: { span: HTMLElement; at: number }[] = [];
      run = current;
      shownRate = null;
      easeFrom = performance.now();
      chipFor = -1;
      $("delta").hidden = true;
      $("rate").textContent = "0.0";
      $("rate").classList.add("idle");
      // The current run, exposed for the console and for scripts that drive this page.
      (window as unknown as { __run: Run }).__run = current;
      // The page shares the GPU with the model, and every repaint takes time from it. So the text
      // and the numbers change 10 times a second and the chart 5 times, not on every frame.
      let ticks = 0;
      timer = setInterval(() => {
        const cutoff = performance.now() - REJECTED_SHOWN_MS;
        while (rejected.length && rejected[0].at < cutoff) rejected.shift()!.span.remove();
        if (waiting.length) {
          output.append(...waiting);
          waiting = [];
          while (output.childElementCount > 700) output.firstElementChild!.remove();
          output.scrollTop = output.scrollHeight;
        }
        showLive(performance.now(), ticks % 2 === 0);
        ticks++;
      }, 100);

      // One generation, or with a fresh continuation every N tokens, one after another from the same prompt.
      const freshEvery = number("fresh-every");
      let remaining = number("max-tokens");
      for (let round = 0; remaining > 0 && !stopping.signal.aborted; round++) {
        if (round > 0) {
          fresh.push(ids.length);
          const gap = document.createElement("span");
          gap.className = "break";
          waiting.push(gap, lead());
          partial = [];
        }
        let produced = 0;
        // A slow pass over many rows is handed to the GPU a few kernels at a time, so the browser can draw while it runs.
        // The first guess is by kernel; after that the last such pass decides, because splitting a fast pass only costs time.
        const smooth = touring || input("smooth").checked;
        const settings: GenerateOptions = {
          maxNewTokens: freshEvery > 0 ? Math.min(remaining, freshEvery) : remaining,
          temperature: number("temperature"),
          topK: number("top-k"),
          seed: number("seed") + round,
          stopAtEndOfText: freshEvery > 0,
          signal: stopping.signal,
          slideTo: SLIDE_TO,
          profileEvery: canProfile ? PROFILE_EVERY : undefined,
          speculation: { drafter: new NgramDrafter(), settings: speculation },
          manyRowKernelsPerSubmit: smooth && engine.options.matmul === "naive" ? DEMO_KERNELS_PER_SUBMIT : undefined,
        };
        const stream = generate(engine, prompt, settings);
        for await (const token of stream) {
          const done = performance.now();
          // A pass slow enough to see gets a line that sweeps across the text card for as long as the last one took: the wait is the model's.
          sweep?.cancel();
          const slow = token.ms >= SLOW_PASS_MS;
          if (token.rows > 1) settings.manyRowKernelsPerSubmit = smooth && slow ? DEMO_KERNELS_PER_SUBMIT : undefined;
          $("pass").classList.toggle("slow", slow);
          if (slow) sweep = $("pass-fill").animate([{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }], { duration: token.ms, fill: "forwards" });
          produced++;
          ids.push(token.id);
          current.generated = ids.length;
          current.context = token.seqLen + 1;
          if (token.phase === "prefill") {
            current.prefill = { rows: token.rows, ms: token.ms };
            // A fresh continuation's pass over the prompt stays inside the rolling rate; any other prefill restarts it.
            if (round > 0 && produced === 1 && !switched) current.stamps.push(done);
            else current.stamps = [done];
          } else {
            current.stamps.push(done);
            if (current.stamps.length > 4000) current.stamps = current.stamps.slice(-1000);
            current.decodeTokens++;
            current.decodeMs += token.ms;
            if (token.pass) {
              current.passes.push({ ...token.pass, ms: token.ms });
              if (current.passes.length > RECENT_PASSES) current.passes.shift();
              if (token.pass.rows === 1) {
                current.oneRowMs.push(token.ms);
                if (current.oneRowMs.length > 64) current.oneRowMs.shift();
              }
              if (speculation.enabled) {
                current.speculation.passes++;
                current.speculation.tokens += token.pass.accepted + 1;
                current.speculation.drafted += token.pass.drafted;
                current.speculation.accepted += token.pass.accepted;
              }
            }
            if (token.profile) {
              const matmuls = token.profile.filter((kernel) => isMatmul(kernel.name));
              current.matmulMs.push(matmuls.reduce((total, kernel) => total + kernel.ns, 0) / 1e6);
              // Without --enable-webgpu-developer-features Chrome coarsens timestamps, and every duration is a multiple of one large step.
              const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
              current.coarseTimestamps = token.profile.reduce((step, kernel) => gcd(step, Math.round(kernel.ns)), 0) >= 10000;
            }
          }
          switched = false;
          if (token.rejected) {
            // The draft the model did not agree with: shown struck through ahead of the model's own token, then removed.
            const span = document.createElement("span");
            span.className = "rejected";
            const draft = decode(token.rejected);
            span.textContent = draft.length > REJECTED_SHOWN_CHARS ? draft.slice(0, REJECTED_SHOWN_CHARS) + "…" : draft;
            waiting.push(span);
            rejected.push({ span, at: done });
          }
          if (token.id !== END_OF_TEXT || freshEvery === 0) partial.push(token.id);
          const text = decode(partial);
          if (partial.length && (!text.includes("\uFFFD") || partial.length >= 4)) {
            const span = document.createElement("span");
            // An accepted draft is tinted, unless it is white space alone: tinted indentation reads as a block, not as a token.
            span.className = token.drafted && text.trim() ? "tok drafted" : token.rejected ? "tok replacement" : "tok";
            span.textContent = text;
            waiting.push(span);
            partial = [];
          }
          const next = takePending();
          if (next) {
            const line = describeChange(engine.options, next.options, speculation.enabled, next.speculate);
            const precisionChanged = engine.options.precision !== next.options.precision;
            if (!same(engine.options, next.options)) {
              await engine.setOptions(next.options, true);
              switched = true;
              current.oneRowMs = [];
            }
            speculation.enabled = next.speculate;
            if (line) {
              // What the page showed just before this switch, unless the figures are to stay measured from the one before.
              const from = current.marks.length ? current.marks[current.marks.length - 1].t : 0;
              const earlier = current.samples.filter((sample) => sample.t >= from).slice(-BEFORE_SAMPLES).map((sample) => sample.rate);
              if (!next.keep || !current.before) current.before = { rate: median(earlier), gauge: precisionChanged ? live.gauge : null, megabytes: precisionChanged ? live.megabytes : null };
              else if (precisionChanged && current.before.gauge === null) Object.assign(current.before, { gauge: live.gauge, megabytes: live.megabytes });
              showFigures = true;
              easeFrom = performance.now();
              current.passes = [];
              switches.push(line.mark);
              const at = performance.now();
              current.marks.push({ t: (at - current.startedAt) / 1000, label: line.mark });
              current.stamps = [at];
              // A switch of speculative decoding alone leaves the kernels, and what was measured of them, as they were.
              if (switched) current.matmulMs = [];
            }
          }
        }
        remaining -= produced;
        if (freshEvery === 0 || produced === 0) break;
      }
      running = false;
      clearInterval(timer);
      output.append(...waiting);
      output.scrollTop = output.scrollHeight;
      setTimeout(() => rejected.forEach(({ span }) => span.remove()), REJECTED_SHOWN_MS);
      showLive(performance.now(), true, true);
      const seconds = (performance.now() - current.startedAt) / 1000;
      setStatus((stopping.signal.aborted ? "Stopped" : "Done") + ": " + ids.length.toLocaleString("en-US") + " tokens in " + seconds.toFixed(2) + " s");

      const key = JSON.stringify([promptText, number("max-tokens"), number("temperature"), number("top-k"), number("seed"), freshEvery]);
      const earlier = finished.findIndex((entry) => entry.key === key);
      let shared = ids.length;
      if (earlier !== -1) {
        const first = ids.findIndex((id, i) => id !== finished[earlier].ids[i]);
        shared = first === -1 ? ids.length : first;
      }
      finished.push({ key, ids });
      const item = document.createElement("li");
      const decodeRate = current.decodeMs > 0 ? (current.decodeTokens / (current.decodeMs / 1000)).toFixed(1) : "–";
      item.textContent = ids.length + " tokens, decode " + decodeRate + " tokens/sec over the run | started with " + describeOptions(started, startedSpeculating) + (switches.length ? " | switched: " + switches.join("; ") : "") + (current.speculation.passes ? " | speculative decoding: " + current.speculation.accepted + " of " + current.speculation.drafted + " draft tokens accepted, " + (current.speculation.tokens / current.speculation.passes).toFixed(2) + " tokens per pass" : "") + (freshEvery > 0 ? " | a fresh continuation every " + freshEvery + " tokens" : "") + (earlier === -1 ? "" : " | first " + shared + " of " + ids.length + " tokens identical to run " + (earlier + 1));
      // The start of the run's text, with everything from the first token that differs from the earlier run marked.
      const SHOWN = 400;
      const runText = document.createElement("div");
      runText.className = "run-text";
      const sharedText = decode(ids.slice(0, Math.min(shared, SHOWN)));
      runText.append(sharedText);
      if (shared < Math.min(ids.length, SHOWN)) {
        const differs = document.createElement("mark");
        differs.textContent = decode(ids.slice(0, SHOWN)).slice(sharedText.length);
        runText.append(differs);
      }
      if (ids.length > SHOWN) runText.append(" …");
      item.append(runText);
      $("history").append(item);
    } catch (error) {
      fail(error);
    } finally {
      running = false;
      clearInterval(timer);
      sweep?.cancel();
      $("pass").classList.remove("slow");
      generateButton.disabled = false;
      stopButton.disabled = true;
    }
  };
  const start = () => {
    finishedRun = generateText();
  };
  generateButton.addEventListener("click", start);

  // The tour presses the same switches a visitor can.
  const settingIds: Record<keyof Omit<RunSettings, "prompt">, string> = { maxTokens: "max-tokens", temperature: "temperature", topK: "top-k", seed: "seed", freshEvery: "fresh-every" };
  const readSettings = (): RunSettings => ({ prompt: $<HTMLTextAreaElement>("prompt").value, maxTokens: number("max-tokens"), temperature: number("temperature"), topK: number("top-k"), seed: number("seed"), freshEvery: number("fresh-every") });
  const tour = createTour({
    choose: (change, speculate, how) => choose(change, speculate ?? wantedSpeculate, how),
    configure: (next) => {
      $<HTMLTextAreaElement>("prompt").value = next.prompt;
      for (const [key, id] of Object.entries(settingIds)) input(id).value = String(next[key as keyof typeof settingIds]);
    },
    settings: readSettings,
    start,
    stop: async () => {
      abort?.abort();
      await finishedRun;
    },
    run: () => run,
    live: () => live,
    generations: () => generations,
    decode,
    narrate,
    closeDrawer: () => setDrawer(false),
    setTouring: (flag) => {
      touring = flag;
      $("tour").textContent = flag ? "Stop the tour" : "Play the tour";
      $("tour").classList.toggle("accent", !flag);
    },
    conditions: [new URLSearchParams(location.search).get("conditions"), describeAdapter(report), /Chrome\/\d+/.exec(navigator.userAgent)?.[0].replace("/", " ")].filter(Boolean).join(" · "),
  });
  $("tour").addEventListener("click", () => (tour.playing() ? tour.stop() : void tour.play().catch(fail)));
  window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (drawerOpen) setDrawer(false);
    else if (tour.playing()) tour.stop();
  });

  setStatus("Ready", "Ready. Weights on the GPU: " + ((weights.bytes + engine.quantizedBytes) / 1e6).toFixed(0) + " MB (fp32 " + (weights.bytes / 1e6).toFixed(0) + " MB, and fp16 and int8 copies beside it), so every switch works while text is streaming.");
  narrate("GPT-2 small · 124 million parameters · hand-written WebGPU shaders", "Press Generate, then flip the steps below while the text streams. Or play the tour.");
  generateButton.disabled = false;
  $<HTMLButtonElement>("tour").disabled = false;
}

main().catch(fail);
