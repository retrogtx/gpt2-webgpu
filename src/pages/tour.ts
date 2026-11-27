// The guided tour: one button that plays the whole story on the real page. It sets the prompt,
// starts generation, presses each switch in the order the project built them, moves the page's
// own camera to what matters, and writes the narration for each beat. Every number it shows,
// the end card included, is measured while it plays.
import prosePrompt from "../../scripts/record-prompt.txt?raw";
import { WORKLOADS } from "../bench/workloads.ts";
import { BASELINE_OPTIONS, type EngineOptions } from "../engine/engine.ts";
import { formatRate, type Run } from "./chart.ts";

export interface RunSettings {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topK: number;
  seed: number;
  /** Start a fresh continuation of the prompt every this many tokens; 0 for never. */
  freshEvery: number;
}

/** The numbers the page last worked out. */
export interface Live {
  /** Tokens per second right now, and the typical value since the last switch. */
  rate: number | null;
  typical: number | null;
  /** GB/s on the gauge, and the same as a share of the measured peak. */
  gauge: number | null;
  share: number | null;
  whole: number | null;
  /** MB of weights the matmuls read for one token at the current precision. */
  megabytes: number;
  drafting: boolean;
  drafted: number;
  accepted: number;
  perPass: number | null;
  speedup: number | null;
  oneRow: number | null;
}

export interface TourApi {
  choose(change: Partial<EngineOptions>, speculate?: boolean, how?: { quiet?: boolean; keep?: boolean }): void;
  configure(settings: RunSettings): void;
  settings(): RunSettings;
  start(): void;
  stop(): Promise<void>;
  run(): Run | null;
  live(): Live;
  narrate(step: string, text: string, keepFigures?: boolean): void;
  closeDrawer(): void;
  setTouring(flag: boolean): void;
  /** The machine and browser, for the end card's small print. */
  conditions: string;
}

// Sampled at temperature 1.0 with top-k 40, GPT-2 small stays on the subject; at 0.8 it starts to loop.
const PROSE: RunSettings = { prompt: prosePrompt.trim(), maxTokens: 1000000, temperature: 1, topK: 40, seed: 1, freshEvery: 600 };
// The text that repeats: the benchmark's getters and setters, decoded greedily. GPT-2 small goes on writing them for as long as it is left to.
const CODE_WORKLOAD = WORKLOADS.find((workload) => workload.name === "code")!;
const CODE: RunSettings = { prompt: CODE_WORKLOAD.prompt, maxTokens: 1000000, temperature: CODE_WORKLOAD.temperature, topK: CODE_WORKLOAD.topK, seed: CODE_WORKLOAD.seed, freshEvery: 0 };

class Stopped extends Error {}

export function createTour(api: TourApi) {
  const $ = (id: string) => document.getElementById(id)!;
  const viewport = $("viewport");
  const camera = $("camera");
  const pointer = $("pointer");
  const card = $("card");
  let playing = false;
  let stopped = false;
  let wake: (() => void) | null = null;
  const state = { state: "idle", beat: "", results: {} as Record<string, number | null> };
  (window as unknown as { __tour: typeof state }).__tour = state;

  const sleep = (ms: number) =>
    new Promise<void>((resolve, reject) => {
      if (stopped) return reject(new Stopped());
      const timer = setTimeout(() => {
        wake = null;
        resolve();
      }, ms);
      wake = () => {
        clearTimeout(timer);
        reject(new Stopped());
      };
    });

  /** Where an element sits in the camera's own coordinates, whatever the camera is doing. */
  const place = (element: HTMLElement) => {
    let x = 0;
    let y = 0;
    for (let e: HTMLElement | null = element; e && e !== camera; e = e.offsetParent as HTMLElement | null) {
      x += e.offsetLeft;
      y += e.offsetTop;
    }
    return { x, y, w: element.offsetWidth, h: element.offsetHeight };
  };

  /** Moves the camera so the named parts fill the view, up to a zoom; null for the whole page. */
  const frame = (ids: string[] | null, zoom = 1.4) => {
    if (!ids) {
      camera.style.transform = "";
      return;
    }
    const boxes = ids.map((id) => place($(id)));
    const left = Math.min(...boxes.map((b) => b.x));
    const top = Math.min(...boxes.map((b) => b.y));
    const right = Math.max(...boxes.map((b) => b.x + b.w));
    const bottom = Math.max(...boxes.map((b) => b.y + b.h));
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    const pad = parseFloat(getComputedStyle(document.documentElement).fontSize) * 1.5;
    const scale = Math.max(1, Math.min(zoom, width / (right - left + 2 * pad), height / (bottom - top + 2 * pad)));
    const clamp = (value: number, low: number) => Math.min(0, Math.max(low, value));
    const tx = clamp(width / 2 - (scale * (left + right)) / 2, width - scale * width);
    const ty = clamp(height / 2 - (scale * (top + bottom)) / 2, height - scale * height);
    camera.style.transform = "translate(" + tx.toFixed(1) + "px, " + ty.toFixed(1) + "px) scale(" + scale.toFixed(4) + ")";
  };

  /** Dims every part of the page but the named ones; null lights everything. */
  const spotlight = (ids: string[] | null) => {
    for (const part of document.querySelectorAll(".focusable")) part.classList.toggle("dimmed", ids !== null && !ids.includes(part.id));
  };

  /** Glides the pointer to a control, presses it, and runs what the press does. */
  const press = async (control: HTMLElement, action: () => void) => {
    const at = place(control);
    pointer.style.transform = "translate(" + (at.x + at.w / 2).toFixed(1) + "px, " + (at.y + at.h / 2 + 2).toFixed(1) + "px)";
    pointer.classList.add("shown");
    await sleep(1000);
    pointer.classList.remove("press");
    void pointer.offsetWidth;
    pointer.classList.add("press");
    await sleep(160);
    action();
  };
  /** Moves the camera to a step of the journey, then presses a control in it. */
  const flip = async (step: string, control: HTMLElement, action: () => void) => {
    spotlight(null);
    frame([step], 1.5);
    await sleep(1000);
    await press(control, action);
  };
  const choice = (group: string, value: string) => $(group).querySelector<HTMLElement>('[data-value="' + value + '"]')!;

  const showCard = (html: string, centred = false) => {
    $("card-inner").classList.toggle("centred", centred);
    $("card-inner").innerHTML = html;
    card.classList.add("shown");
    card.setAttribute("aria-hidden", "false");
  };
  const hideCard = () => {
    card.classList.remove("shown");
    card.setAttribute("aria-hidden", "true");
  };
  const beat = (name: string) => {
    state.beat = name;
  };
  const note = (name: string) => {
    state.results[name] = api.live().typical;
  };
  const brand = '<p class="eyebrow"><i></i>GPT-2 small on WebGPU</p>';

  async function script() {
    const results = state.results;
    const quiet = { quiet: true };
    api.closeDrawer();
    await api.stop();
    api.choose(BASELINE_OPTIONS, false, quiet);
    frame(null);
    spotlight(null);
    const strip = place($("journey"));
    pointer.style.transform = "translate(" + (strip.x + strip.w / 2).toFixed(1) + "px, " + (strip.y - 40).toFixed(1) + "px)";

    beat("title");
    showCard(brand + "<h2>A language model, running in this browser tab.</h2>" + '<p class="sub">GPT-2 small on an inference engine written from scratch in TypeScript and WebGPU. Then made faster, one switch at a time.</p>', true);
    api.configure(PROSE);
    await sleep(4400);

    // The naive baseline.
    beat("baseline");
    api.narrate("Where it starts · the naive baseline", "The simplest version that works. To write one more token, it reruns the whole text.");
    api.start();
    await sleep(600);
    hideCard();
    await sleep(4200);
    frame(["meter"], 1.3);
    spotlight(["meter"]);
    await sleep(4200);
    note("baseline");

    // Step 1: the KV cache.
    beat("kv-cache");
    await flip("step-kv", $("kv-cache"), () => {
      api.narrate("Step 1 · KV cache", "Keep what earlier tokens already computed. Now a new token runs one row, not the whole text.");
      api.choose({ kvCache: true }, undefined, quiet);
    });
    await sleep(350);
    await press($("logits-last"), () => api.choose({ logits: "last" }, undefined, { quiet: true, keep: true }));
    await sleep(700);
    pointer.classList.remove("shown");
    frame(["meter"], 1.3);
    spotlight(["meter"]);
    await sleep(4300);
    note("kvCache");

    // Step 2: the matmul kernels.
    beat("matmul");
    await flip("step-matmul", choice("matmul", "blocked"), () => {
      api.narrate("Step 2 · Matmul kernels", "Rewrite the matmul, the kernel every layer leans on, so the whole GPU works on each token.");
      api.choose({ matmul: "blocked" }, undefined, quiet);
    });
    await sleep(350);
    await press(choice("matvec", "split"), () => api.choose({ matvec: "split" }, undefined, { quiet: true, keep: true }));
    await sleep(700);
    pointer.classList.remove("shown");
    frame(["meter"], 1.3);
    spotlight(["meter"]);
    await sleep(4300);
    note("matmul");

    // Step 3: layernorm and attention.
    beat("others");
    await flip("step-others", $("others"), () => {
      api.narrate("Step 3 · Layernorm and attention", "Give layernorm and attention the same treatment. What is left is mostly reading weights from memory.");
      api.choose({ others: "fast" }, undefined, quiet);
    });
    await sleep(700);
    pointer.classList.remove("shown");
    frame(["meter", "gauge"], 1.3);
    spotlight(["meter", "gauge"]);
    await sleep(4200);
    note("others");

    // The roofline: memory is now the limit.
    beat("gauge");
    api.narrate("Why it stops here", "Every token reads " + api.live().megabytes.toFixed(0) + " MB of weights, and the bar shows how close the GPU already is to the fastest it can read. Memory is the limit.");
    frame(["gauge"], 1.6);
    spotlight(["gauge", "meter"]);
    await sleep(6200);

    // Step 4: smaller weights.
    beat("precision");
    await flip("step-precision", choice("precision", "fp16"), () => {
      api.narrate("Step 4 · Smaller weights", "So store the weights in half the bytes. Tokens per second go up, while gigabytes per second go down.");
      api.choose({ precision: "fp16" }, undefined, quiet);
    });
    await sleep(700);
    pointer.classList.remove("shown");
    frame(["meter", "gauge"], 1.3);
    spotlight(["meter", "gauge"]);
    await sleep(4300);
    note("fp16");
    await flip("step-precision", choice("precision", "int8-mixed"), () => {
      api.narrate("Step 4 · Smaller weights", "A third of the bytes: 8-bit matrices and a 16-bit token table. 98% of next-token choices stay the same.");
      api.choose({ precision: "int8-mixed" }, undefined, { quiet: true, keep: true });
    });
    await sleep(700);
    pointer.classList.remove("shown");
    frame(["meter", "gauge"], 1.3);
    spotlight(["meter", "gauge"]);
    await sleep(4300);
    note("mixed");

    // Step 5: speculative decoding, on text that repeats.
    beat("speculative-code");
    await api.stop();
    frame(null);
    spotlight(null);
    api.configure(CODE);
    api.narrate("Step 5 · Speculative decoding", "One more idea. When text repeats, guess the next few tokens by copying, and check the whole guess in one pass.");
    api.start();
    await sleep(3400);
    note("codeOff");
    await flip("step-speculate", $("speculate"), () => api.choose({}, true, quiet));
    await sleep(700);
    pointer.classList.remove("shown");
    frame(null);
    spotlight(["text-card", "meter"]);
    await sleep(2200);
    api.narrate("Step 5 · Speculative decoding", "Tinted tokens were guessed and accepted. The text is exactly the same; it takes fewer passes.", true);
    await sleep(3200);
    frame(["meter"], 1.3);
    spotlight(["meter"]);
    await sleep(3600);
    note("codeOn");

    // And on prose, where there is little to copy.
    beat("speculative-prose");
    await api.stop();
    frame(null);
    spotlight(["text-card", "meter"]);
    api.configure({ ...PROSE, seed: 7 });
    api.narrate("Step 5 · On ordinary prose", "Prose rarely repeats, so there is almost nothing to copy. It drafts very little, and the speed stays where it was.");
    api.start();
    await sleep(2600);
    frame(["meter"], 1.3);
    spotlight(["meter"]);
    await sleep(4200);
    note("prose");
    results.prosePerPass = api.live().perPass;
    results.proseSpeedup = api.live().speedup;

    // The end card: this run's own numbers.
    beat("end");
    await api.stop();
    const show = (value: number | null | undefined) => (value === null || value === undefined ? "–" : formatRate(value));
    const times = results.baseline && results.mixed ? Math.round(results.mixed / results.baseline) : null;
    showCard(
      brand +
        "<h2><b>" + show(results.baseline) + "</b> → <b>" + show(results.mixed) + "</b> tokens per second" + (times ? ", <em>" + times + "× faster</em>" : "") + ".</h2>" +
        '<p class="sub">The same model on the same GPU' + (results.codeOn ? ", and <b>" + show(results.codeOn) + "</b> tokens per second when the text repeats" : "") + ".</p>" +
        '<div class="facts">' +
        "<div><strong>In the browser</strong>Chrome and WebGPU. No server, no install.</div>" +
        "<div><strong>From scratch</strong>TypeScript and hand-written compute shaders, checked layer by layer against PyTorch.</div>" +
        "<div><strong>On this machine</strong>Nothing leaves it. Every switch stays in the page.</div>" +
        "</div>" +
        '<p class="small">Measured live while this tour played: the median of tokens finished per second in each step, timed after the GPU work is read back. A 413-token prompt sampled at temperature 1.0 with top-k 40, restarted every 600 tokens; the last step stores weights as int8 with an fp16 token table. The repeating text is a short code prompt, decoded greedily. ' + api.conditions + ".</p>" +
        '<p><button class="button primary" id="card-close">Back to the demo</button></p>',
    );
    $("card-close").addEventListener("click", hideCard);
    // The page behind the card is put back only once the card covers it.
    await sleep(900);
    api.narrate("The tour is over", "Every step is still a switch. Flip any of them, or type your own prompt.");
  }

  async function play() {
    if (playing) return;
    playing = true;
    stopped = false;
    state.state = "playing";
    state.results = {};
    const saved = api.settings();
    api.setTouring(true);
    try {
      await script();
      state.state = "done";
    } catch (error) {
      await api.stop();
      hideCard();
      state.state = "stopped";
      if (!(error instanceof Stopped)) throw error;
      api.narrate("The tour was stopped", "The switches are where the tour left them. Flip any of them, or type your own prompt.");
    } finally {
      pointer.classList.remove("shown");
      frame(null);
      spotlight(null);
      api.configure(saved);
      api.setTouring(false);
      playing = false;
    }
  }

  return {
    play,
    playing: () => playing,
    stop: () => {
      stopped = true;
      wake?.();
    },
  };
}
