import { isMatmul, matmulWeightBytes, MEASURED_PEAK_GB_PER_SEC, QUOTED_PEAK_GB_PER_SEC, weightBytesPerToken } from "../engine/bandwidth.ts";
import { BASELINE_OPTIONS, Engine, QUANTIZED_KERNELS, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import type { MatmulName } from "../engine/matmul.ts";
import { NgramDrafter, SPECULATION_DEFAULTS, type SpeculationSettings } from "../engine/speculate.ts";
import { requestGpu, WebGpuUnavailable } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import type { Precision } from "../model/quantize.ts";
import { decode, encode } from "../tokenizer.ts";
import { gpuPanel } from "./gpu-panel.ts";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $<HTMLParagraphElement>("status");
const output = $<HTMLDivElement>("output");
const generateButton = $<HTMLButtonElement>("generate");
const stopButton = $<HTMLButtonElement>("stop");
const number = (id: string) => Number($<HTMLInputElement>(id).value);

// The choices this page offers. The engine has more (split-transposed, int8-tensor); the Benchmark page uses those.
const MATMUL_CHOICES: MatmulName[] = ["naive", "tiled", "blocked"];
const MATVEC_CHOICES: MatmulName[] = ["naive", "split"];
const PRECISION_CHOICES: Precision[] = ["fp32", "fp16", "int8", "int8-mixed"];
const EVERYTHING_ON: EngineOptions = { matmul: "blocked", matvec: "split", others: "fast", logits: "last", kvCache: true, precision: "int8-mixed" };
const PRECISION_HINTS: Record<string, string> = {
  fp32: "As trained: 498 MB on the GPU, and every token reads nearly all of it.",
  fp16: "Half the bytes: 251 MB. Picks the same next token as fp32 at 99.8% of positions.",
  int8: "A quarter of the bytes: 128 MB, one scale per row. Same next token as fp32 at 85.6% of positions.",
  "int8-mixed": "int8 block matrices, fp16 token table: 166 MB. Same next token as fp32 at 98.0% of positions.",
};
const CONTROL_IDS: Record<keyof EngineOptions, string> = { kvCache: "kv-cache", logits: "logits-last", matmul: "matmul", matvec: "matvec", others: "others", precision: "precision" };
const NEEDS_FAST_MATMULS = "fp16 and int8 weights are read only by the blocked and split matmuls. Choose blocked for the prompt and split for each new token first.";
const GAUGE_MAX = 300; // GB/s at the right end of the bar
const PROFILE_EVERY = 8;
const SLIDE_TO = 256;
const COARSE_PROFILES = 24; // timed tokens averaged when Chrome coarsens GPU timestamps
const REJECTED_SHOWN_MS = 800; // how long a rejected draft stays in the text before it gives way
const RECENT_PASSES = 256; // decode passes the speculative-decoding numbers look back over
const SPECULATE_HINT = "Guess the next tokens by copying what followed the same words earlier in the text, and check the whole guess in one pass. The text does not change; the number of passes does.";
const SPECULATE_NEEDS_CACHE = "Needs the KV cache: a draft is checked by one cached pass. Turn the KV cache on first.";

function fail(error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  status.className = "error";
  status.textContent = error instanceof WebGpuUnavailable ? "WebGPU is not available. " + message : message;
  console.error(error);
}

const same = (a: EngineOptions, b: EngineOptions) => (Object.keys(a) as (keyof EngineOptions)[]).every((key) => a[key] === b[key]);
const quantizedAllowed = (o: EngineOptions) => QUANTIZED_KERNELS.includes(o.matmul) && QUANTIZED_KERNELS.includes(o.matvec);

/** Lights an element up for a moment. */
function flash(element: Element) {
  element.classList.remove("changed");
  void (element as HTMLElement).offsetWidth;
  element.classList.add("changed");
}

/** What changed between two sets of options, in the page's words. */
function describeSwitch(before: EngineOptions, after: EngineOptions, speculateBefore: boolean, speculateAfter: boolean): string {
  const parts: string[] = [];
  if (speculateBefore !== speculateAfter) parts.push("speculative decoding " + (speculateAfter ? "on" : "off"));
  if (before.kvCache !== after.kvCache) parts.push("KV cache " + (after.kvCache ? "on" : "off"));
  if (before.logits !== after.logits) parts.push(after.logits === "last" ? "last-position logits" : "logits for every position");
  if (before.matmul !== after.matmul) parts.push("prompt matmul: " + after.matmul);
  if (before.matvec !== after.matvec) parts.push("token matmul: " + after.matvec);
  if (before.others !== after.others) parts.push(after.others + " layernorm and attention");
  if (before.precision !== after.precision) parts.push(after.precision + " weights");
  if (parts.length <= 2) return parts.join(", ");
  return same(after, EVERYTHING_ON) && speculateAfter ? "everything on" : same(after, BASELINE_OPTIONS) && !speculateAfter ? "naive baseline" : parts.length + " switches";
}

const describeOptions = (o: EngineOptions, speculate: boolean) => (speculate ? "speculative decoding, " : "") + "KV cache " + (o.kvCache ? "on" : "off") + ", logits " + o.logits + ", matmul " + o.matmul + " / " + o.matvec + ", layernorm and attention " + o.others + ", weights " + o.precision;

/** Tokens finished per second over the last second, and over at least the last four tokens. */
function rollingRate(stamps: number[], now: number): number | null {
  let first = stamps.length - 1;
  while (first > 0 && (stamps[first - 1] >= now - 1000 || stamps.length - first < 5)) first--;
  const count = stamps.length - 1 - first;
  return count > 0 ? (count * 1000) / (stamps[stamps.length - 1] - stamps[first]) : null;
}

interface Run {
  startedAt: number;
  /** When each decode token finished, since the last switch or prefill. */
  stamps: number[];
  /** The rolling rate, sampled ten times a second, and where each switch happened, in seconds since the start. */
  samples: { t: number; rate: number }[];
  marks: { t: number; label: string }[];
  /** GPU milliseconds the matmuls took in each profiled decode pass since the last switch. */
  matmulMs: number[];
  coarseTimestamps: boolean;
  decodeTokens: number;
  decodeMs: number;
  generated: number;
  context: number;
  prefill: { rows: number; ms: number } | null;
  /** Decode passes since the last switch, newest last, at most RECENT_PASSES: rows, draft tokens, accepted ones, wall-clock ms. */
  passes: { rows: number; drafted: number; accepted: number; ms: number }[];
  /** Wall-clock ms of recent one-token decode passes since the engine's options last changed: what a token costs without drafting. */
  oneRowMs: number[];
  /** Totals over the passes of this run that ran with speculative decoding on. */
  speculation: { passes: number; tokens: number; drafted: number; accepted: number };
  /** Every token generated so far. */
  ids: number[];
}

function drawChart(canvas: HTMLCanvasElement, run: Run | null) {
  const scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
  if (canvas.height !== Math.round(height * scale)) canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const ink = getComputedStyle(document.body).color;
  const plot = { left: 46, right: width - 14, top: 44, bottom: height - 22 };
  const tMax = Math.max(10, run && run.samples.length ? run.samples[run.samples.length - 1].t : 0);
  const x = (t: number) => plot.left + (t / tMax) * (plot.right - plot.left);
  // Log scale from 1 to 2,000 tokens/sec.
  const y = (rate: number) => plot.bottom - (Math.log10(Math.min(2000, Math.max(1, rate))) / Math.log10(2000)) * (plot.bottom - plot.top);
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (const decade of [1, 10, 100, 1000]) {
    ctx.globalAlpha = 0.18;
    ctx.strokeStyle = ink;
    ctx.beginPath();
    ctx.moveTo(plot.left, y(decade));
    ctx.lineTo(plot.right, y(decade));
    ctx.stroke();
    ctx.globalAlpha = 0.7;
    ctx.fillStyle = ink;
    ctx.textAlign = "right";
    ctx.fillText(decade.toLocaleString("en-US"), plot.left - 6, y(decade) + 4);
  }
  const step = tMax <= 20 ? 2 : tMax <= 60 ? 10 : tMax <= 180 ? 20 : 60;
  ctx.textAlign = "center";
  for (let t = 0; t <= tMax; t += step) ctx.fillText(t + " s", x(t), height - 6);
  if (!run) {
    ctx.globalAlpha = 1;
    return;
  }
  // Switches: a dashed line each, labelled above the plot on the first of three rows where the label fits.
  ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  const rowEnds = [0, 0, 0];
  for (const mark of run.marks) {
    const labelWidth = ctx.measureText(mark.label).width;
    const left = Math.min(x(mark.t) + 4, width - 4 - labelWidth);
    let row = rowEnds.findIndex((end) => end + 8 <= left);
    if (row !== -1) rowEnds[row] = left + labelWidth;
    ctx.globalAlpha = 0.55;
    ctx.strokeStyle = ink;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x(mark.t), plot.top - 30 + Math.max(0, row) * 12);
    ctx.lineTo(x(mark.t), plot.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 0.95;
    ctx.fillStyle = ink;
    // A switch too close to the ones before it for any row gets its line and no label.
    if (row !== -1) ctx.fillText(mark.label, left, plot.top - 24 + row * 12);
  }
  ctx.globalAlpha = 1;
  // The typical tokens/sec between one switch and the next, written above the line.
  ctx.fillStyle = "#0969da";
  ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  const edges = [0, ...run.marks.map((mark) => mark.t), Infinity];
  for (let i = 0; i + 1 < edges.length; i++) {
    const rates = run.samples.filter((sample) => sample.t >= edges[i] && sample.t < edges[i + 1]).map((sample) => sample.rate).sort((a, b) => a - b);
    if (rates.length < 5) continue;
    const median = rates[rates.length >> 1];
    const text = median >= 100 ? median.toFixed(0) : median.toFixed(1);
    const from = x(edges[i]);
    const to = x(Math.min(edges[i + 1], run.samples[run.samples.length - 1].t));
    if (to - from >= ctx.measureText(text).width + 8) ctx.fillText(text, (from + to) / 2, y(median) - 9);
  }
  ctx.strokeStyle = "#0969da";
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  run.samples.forEach((sample, i) => (i ? ctx.lineTo(x(sample.t), y(sample.rate)) : ctx.moveTo(x(sample.t), y(sample.rate))));
  ctx.stroke();
  const last = run.samples[run.samples.length - 1];
  if (last) {
    ctx.fillStyle = "#0969da";
    ctx.beginPath();
    ctx.arc(x(last.t), y(last.rate), 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

async function main() {
  const { device, report } = await requestGpu();
  $("gpu").innerHTML = gpuPanel(report);
  device.lost.then((info) => fail(new Error("The GPU device was lost: " + info.message)));
  device.addEventListener("uncapturederror", (event) => fail(new Error(event.error.message)));

  const weights = await loadModel(device, undefined, (received, total) => {
    status.textContent = "Loading weights: " + (received / 1e6).toFixed(0) + " of " + (total / 1e6).toFixed(0) + " MB";
  });
  const engine = await Engine.create(device, weights, BASELINE_OPTIONS);
  // A switch during generation has to cost nothing, so every precision's weights stay on the
  // GPU and every pipeline is compiled and run once before the first prompt.
  engine.retainQuantized = true;
  const settings: EngineOptions[] = [];
  for (const matmul of MATMUL_CHOICES) for (const matvec of MATVEC_CHOICES) for (const others of ["naive", "fast"] as const) settings.push({ ...BASELINE_OPTIONS, matmul, matvec, others });
  for (const precision of PRECISION_CHOICES.slice(1)) for (const others of ["naive", "fast"] as const) settings.push({ ...EVERYTHING_ON, others, precision });
  for (const [i, options] of settings.entries()) {
    status.textContent = "Preparing every kernel and every precision so switches are instant: " + (i + 1) + " of " + settings.length + (options.precision === "fp32" ? "" : " (" + options.precision + " weights)");
    await engine.setOptions(options);
    await engine.forward([0, 0]);
    await engine.forward([0]);
    await engine.extend([0, 0]);
    await engine.extend([0]);
  }
  const canProfile = device.features.has("timestamp-query");

  // The controls. wanted is what they show; while text is streaming it is applied after the token in flight.
  let wanted: EngineOptions = { ...BASELINE_OPTIONS };
  let wantedSpeculate = false;
  let pending: { options: EngineOptions; speculate: boolean } | null = null;
  // What generation reads before every decode pass; enabled follows the switch once the token in flight is done.
  const speculation: SpeculationSettings = { ...SPECULATION_DEFAULTS, enabled: false };
  let speculateNote = "";
  const takePending = () => {
    const next = pending;
    pending = null;
    return next;
  };
  let running = false;
  let note = "";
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
    $<HTMLInputElement>("kv-cache").checked = wanted.kvCache;
    $<HTMLInputElement>("logits-last").checked = wanted.logits === "last";
    $<HTMLInputElement>("others").checked = wanted.others === "fast";
    for (const [id, value] of [["matmul", wanted.matmul], ["matvec", wanted.matvec], ["precision", wanted.precision]]) {
      for (const button of $(id).querySelectorAll("button")) button.setAttribute("aria-checked", String(button.dataset.value === value));
    }
    const allowed = quantizedAllowed(wanted);
    for (const button of $("precision").querySelectorAll("button")) button.disabled = !allowed && button.dataset.value !== "fp32";
    $("precision-hint").textContent = note || (allowed ? PRECISION_HINTS[wanted.precision] : NEEDS_FAST_MATMULS);
    $<HTMLInputElement>("speculate").checked = wantedSpeculate;
    $<HTMLInputElement>("speculate").disabled = !wanted.kvCache;
    $("speculate-hint").textContent = speculateNote || (wanted.kvCache ? SPECULATE_HINT : SPECULATE_NEEDS_CACHE);
  };
  const choose = (change: Partial<EngineOptions>, speculate = wantedSpeculate) => {
    const next = { ...wanted, ...change };
    note = "";
    speculateNote = "";
    if (speculate && !next.kvCache) {
      // Drafts are checked by a cached pass, so without the cache the switch goes back off and the page says so.
      if (wantedSpeculate) speculateNote = "Speculative decoding is off again: it needs the KV cache.";
      speculate = false;
    }
    if (speculate !== wantedSpeculate) flash($("speculate").closest("fieldset")!);
    wantedSpeculate = speculate;
    if (next.precision !== "fp32" && !quantizedAllowed(next)) {
      // The engine refuses quantized weights with the older kernels, so the weights go back to fp32 and the page says so.
      note = "Weights are back to fp32: " + next.precision + " weights are read only by the blocked and split matmuls.";
      next.precision = "fp32";
    }
    // The groups whose setting changed light up for a moment, so a viewer sees what was flipped.
    for (const [key, id] of Object.entries(CONTROL_IDS)) {
      if (next[key as keyof EngineOptions] === wanted[key as keyof EngineOptions]) continue;
      flash($(id).closest("fieldset")!);
    }
    wanted = next;
    showControls();
    if (running) pending = { options: wanted, speculate: wantedSpeculate };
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
  $("mark-quoted").style.left = (QUOTED_PEAK_GB_PER_SEC / GAUGE_MAX) * 100 + "%";
  $("gauge-definition").textContent = canProfile
    ? "GB/s = bytes of weights the matmuls read for one token (each matrix once, at the current precision) ÷ the GPU time those matmuls took, timed on one token in " + PROFILE_EVERY + ". Pale line: the same bytes ÷ the whole token's time."
    : "This browser has no GPU timestamp queries, so the bar is the weights one token reads times tokens per second: the whole token, not the matmuls alone.";
  const chart = $<HTMLCanvasElement>("chart");
  drawChart(chart, null);

  let run: Run | null = null;
  const showLive = (now: number, withChart: boolean) => {
    if (!run) return;
    const rate = rollingRate(run.stamps, now);
    $("rate").textContent = rate === null ? "–" : rate >= 100 ? rate.toFixed(0) : rate.toFixed(1);
    if (rate !== null) run.samples.push({ t: (now - run.startedAt) / 1000, rate });
    if (run.prefill) {
      $("prefill").textContent = run.prefill.ms.toFixed(0) + " ms";
      $("prefill-label").textContent = "last prefill: " + run.prefill.rows + " tokens in one pass, " + (run.prefill.ms / run.prefill.rows).toFixed(2) + " ms each";
    }
    $("decode-rate").textContent = run.decodeMs > 0 ? (run.decodeTokens / (run.decodeMs / 1000)).toFixed(1) : "–";
    $("count").textContent = String(run.generated);
    $("count-label").textContent = "tokens generated; " + run.context + " of " + engine.maxTokens + " in context";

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
    $("spec-accept").textContent = drafting && drafted > 0 ? ((accepted / drafted) * 100).toFixed(0) + "%" : "–";
    $("spec-accept-label").textContent = !drafting ? "draft tokens accepted (speculative decoding is off)" : drafted > 0 ? "of draft tokens accepted: " + accepted + " of the last " + drafted : "no drafts yet: nothing in the text has repeated";
    $("spec-per-pass").textContent = drafting && perPass !== null ? perPass.toFixed(2) : "–";
    $("spec-speedup").textContent = speedup === null ? "–" : speedup.toFixed(2) + "×";
    $("spec-speedup-label").textContent = speedup === null || oneRow === null ? "against one token per pass" : "against one token per pass, which runs at " + (1000 / oneRow).toFixed(0) + " tokens/sec here";

    // With drafts a pass runs several rows, so the whole-token figure is taken from the one-token passes.
    const whole = drafting ? (oneRow === null ? null : (weightBytesPerToken(engine) * (1000 / oneRow)) / 1e9) : rate === null ? null : (weightBytesPerToken(engine) * rate) / 1e9;
    const recent = run.matmulMs.slice(run.coarseTimestamps ? -COARSE_PROFILES : -6);
    const matmuls = recent.length ? matmulWeightBytes(engine) / (recent.reduce((a, b) => a + b, 0) / recent.length) / 1e6 : null;
    const shown = canProfile ? matmuls : whole;
    $("gauge-value").textContent = shown === null ? "–" : shown.toFixed(shown < 10 ? 1 : 0) + " GB/s";
    $("gauge-share").textContent = shown === null ? "of weights read" : ((shown / MEASURED_PEAK_GB_PER_SEC) * 100).toFixed(0) + "% of the measured peak" + (whole === null || !canProfile ? "" : "; " + whole.toFixed(whole < 10 ? 1 : 0) + " GB/s over the whole token");
    $("gauge-fill").style.width = Math.min(100, ((shown ?? 0) / GAUGE_MAX) * 100) + "%";
    $("gauge-whole").style.width = canProfile ? Math.min(100, ((whole ?? 0) / GAUGE_MAX) * 100) + "%" : "0";
    const o = engine.options;
    const share = shown === null ? "" : ((shown / MEASURED_PEAK_GB_PER_SEC) * 100).toFixed(0) + "%";
    const megabytes = (matmulWeightBytes(engine) / 1e6).toFixed(0) + " MB";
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
    if (run.coarseTimestamps && canProfile) $("gauge-definition").textContent = "GB/s = bytes of weights the matmuls read for one token ÷ the GPU time those matmuls took. Chrome coarsens GPU timestamps unless started with --enable-webgpu-developer-features, so this is an average over " + COARSE_PROFILES + " timed tokens. Pale line: the same bytes ÷ the whole token's time.";
    if (withChart) drawChart(chart, run);
  };

  // Finished runs, in the order of the list on the page, so a run can be compared with an earlier one of the same prompt and settings.
  const finished: { key: string; ids: number[] }[] = [];
  let abort: AbortController | null = null;
  stopButton.addEventListener("click", () => abort?.abort());
  generateButton.addEventListener("click", async () => {
    const promptText = $<HTMLTextAreaElement>("prompt").value;
    const prompt = encode(promptText);
    if (prompt.length === 0) return fail(new Error("Type a prompt first."));
    if (prompt.length >= engine.maxTokens) return fail(new Error("The prompt is " + prompt.length + " tokens; the model holds " + engine.maxTokens + "."));
    abort = new AbortController();
    let timer: ReturnType<typeof setInterval> | undefined;
    generateButton.disabled = true;
    stopButton.disabled = false;
    status.className = "";
    try {
      await engine.setOptions(wanted);
      pending = null;
      speculation.enabled = wantedSpeculate;
      running = true;
      const started = engine.options;
      const startedSpeculating = speculation.enabled;
      const switches: string[] = [];
      status.textContent = "Generating; the prompt is " + prompt.length + " tokens. Flip any switch while the text streams.";
      output.replaceChildren();
      const lead = document.createElement("span");
      lead.className = "muted";
      lead.textContent = (promptText.length > 160 ? "… " : "") + promptText.slice(-160);
      output.append(lead);
      const ids: number[] = [];
      // Tokens wait here until the next frame, and a character split across tokens waits for its last one.
      let waiting: Node[] = [];
      let partial: number[] = [];
      let switched = false;
      const current: Run = { startedAt: performance.now(), stamps: [], samples: [], marks: [], matmulMs: [], coarseTimestamps: false, decodeTokens: 0, decodeMs: 0, generated: 0, context: prompt.length, prefill: null, passes: [], oneRowMs: [], speculation: { passes: 0, tokens: 0, drafted: 0, accepted: 0 }, ids };
      // Rejected drafts on the page, oldest first, each removed once it has been shown for REJECTED_SHOWN_MS.
      const rejected: { span: HTMLElement; at: number }[] = [];
      run = current;
      // Scripts that drive this page (scripts/record.ts) read the run from here.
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

      const stream = generate(engine, prompt, {
        maxNewTokens: number("max-tokens"),
        temperature: number("temperature"),
        topK: number("top-k"),
        seed: number("seed"),
        stopAtEndOfText: false,
        signal: abort.signal,
        slideTo: SLIDE_TO,
        profileEvery: canProfile ? PROFILE_EVERY : undefined,
        speculation: { drafter: new NgramDrafter(), settings: speculation },
      });
      for await (const token of stream) {
        const done = performance.now();
        ids.push(token.id);
        current.generated = ids.length;
        current.context = token.seqLen + 1;
        if (token.phase === "prefill") {
          current.prefill = { rows: token.rows, ms: token.ms };
          current.stamps = [done];
          // A prefill that a switch caused lights up its tile: with the cache on, it is where the prompt's matmul kernel shows.
          if (switched) flash($("prefill").parentElement!);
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
          span.textContent = decode(token.rejected);
          waiting.push(span);
          rejected.push({ span, at: done });
        }
        partial.push(token.id);
        const text = decode(partial);
        if (!text.includes("\uFFFD") || partial.length >= 4) {
          const span = document.createElement("span");
          span.className = token.drafted ? "tok drafted" : token.rejected ? "tok replacement" : "tok";
          span.textContent = text;
          waiting.push(span);
          partial = [];
        }
        const next = takePending();
        if (next) {
          const label = describeSwitch(engine.options, next.options, speculation.enabled, next.speculate);
          if (!same(engine.options, next.options)) {
            await engine.setOptions(next.options, true);
            switched = true;
            current.oneRowMs = [];
          }
          speculation.enabled = next.speculate;
          if (label) {
            current.passes = [];
            switches.push(label);
            const at = performance.now();
            current.marks.push({ t: (at - current.startedAt) / 1000, label });
            current.stamps = [at];
            // A switch of speculative decoding alone leaves the kernels, and what was measured of them, as they were.
            if (switched) current.matmulMs = [];
            const chip = document.createElement("span");
            chip.className = "chip";
            chip.textContent = label;
            waiting.push(chip);
          }
        }
      }
      running = false;
      clearInterval(timer);
      output.append(...waiting);
      output.scrollTop = output.scrollHeight;
      setTimeout(() => rejected.forEach(({ span }) => span.remove()), REJECTED_SHOWN_MS);
      showLive(performance.now(), true);
      const seconds = (performance.now() - current.startedAt) / 1000;
      status.textContent = (abort.signal.aborted ? "Stopped" : "Done") + ": " + ids.length + " tokens in " + seconds.toFixed(2) + " s.";

      const key = JSON.stringify([promptText, number("max-tokens"), number("temperature"), number("top-k"), number("seed")]);
      const earlier = finished.findIndex((entry) => entry.key === key);
      let shared = ids.length;
      if (earlier !== -1) {
        const first = ids.findIndex((id, i) => id !== finished[earlier].ids[i]);
        shared = first === -1 ? ids.length : first;
      }
      finished.push({ key, ids });
      const item = document.createElement("li");
      const decodeRate = current.decodeMs > 0 ? (current.decodeTokens / (current.decodeMs / 1000)).toFixed(1) : "–";
      item.textContent = ids.length + " tokens, decode " + decodeRate + " tokens/sec over the run | started with " + describeOptions(started, startedSpeculating) + (switches.length ? " | switched: " + switches.join("; ") : "") + (current.speculation.passes ? " | speculative decoding: " + current.speculation.accepted + " of " + current.speculation.drafted + " draft tokens accepted, " + (current.speculation.tokens / current.speculation.passes).toFixed(2) + " tokens per pass" : "") + (earlier === -1 ? "" : " | first " + shared + " of " + ids.length + " tokens identical to run " + (earlier + 1));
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
      $<HTMLDetailsElement>("runs").open = true;
    } catch (error) {
      fail(error);
    } finally {
      running = false;
      clearInterval(timer);
      generateButton.disabled = false;
      stopButton.disabled = true;
    }
  });

  status.textContent = "Ready. Weights on the GPU: " + ((weights.bytes + engine.quantizedBytes) / 1e6).toFixed(0) + " MB (fp32 " + (weights.bytes / 1e6).toFixed(0) + " MB, and fp16 and int8 copies beside it), so every switch works while text is streaming.";
  generateButton.disabled = false;
}

main().catch(fail);
