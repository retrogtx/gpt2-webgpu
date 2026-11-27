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

/** One press of Generate: its prompt, every token written, and where each fresh continuation of the prompt began. */
export interface Generation {
  prompt: string;
  ids: number[];
  fresh: number[];
}

export interface TourApi {
  choose(change: Partial<EngineOptions>, speculate?: boolean, how?: { quiet?: boolean; keep?: boolean }): void;
  configure(settings: RunSettings): void;
  settings(): RunSettings;
  start(): void;
  stop(): Promise<void>;
  run(): Run | null;
  live(): Live;
  generations(): Generation[];
  decode(ids: number[]): string;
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

// How much larger the tour draws the step it is about to flip.
const LIFT = 1.3;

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
  const state = { state: "idle", beat: "", results: {} as Record<string, number | null>, transcript: [] as { beat: string; parts: { prompt?: string; text: string }[] }[] };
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
  const frame = (ids: string[] | null, zoom = 1.4, margin = 1.5) => {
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
    const pad = parseFloat(getComputedStyle(document.documentElement).fontSize) * margin;
    const scale = Math.max(1, Math.min(zoom, width / (right - left + 2 * pad), height / (bottom - top + 2 * pad)));
    const clamp = (value: number, low: number) => Math.min(0, Math.max(low, value));
    const tx = clamp(width / 2 - (scale * (left + right)) / 2, width - scale * width);
    const ty = clamp(height / 2 - (scale * (top + bottom)) / 2, height - scale * height);
    camera.style.transform = "translate(" + tx.toFixed(1) + "px, " + ty.toFixed(1) + "px) scale(" + scale.toFixed(4) + ")";
  };

  /** Dims every part of the page but the named ones, or hides them when the frame would crop them; null lights everything. */
  const spotlight = (ids: string[] | null, hide = false) => {
    for (const part of document.querySelectorAll(".focusable")) {
      const lit = ids === null || ids.includes(part.id);
      part.classList.toggle("dimmed", !lit && !hide);
      part.classList.toggle("gone", !lit && hide);
    }
  };
  // The tour's three shots. Wide is the whole page. Heroes keeps the page whole and lights the text and the number.
  // Close goes in on the number and the gauge until the text is out of frame, and hides everything else.
  const wide = () => {
    frame(null);
    spotlight(null);
    lift(null);
  };
  const heroes = () => {
    frame(null);
    spotlight(["text-card", "meter"]);
    lift(null);
  };
  const close = () => {
    frame(["meter", "gauge"], 2.1, 1.25);
    spotlight(["meter", "gauge"], true);
    lift(null);
  };
  /** Draws one step of the journey larger, about its bottom edge, and fades the other steps; null puts them back. */
  let lifted: HTMLElement | null = null;
  const lift = (step: string | null) => {
    lifted = step ? $(step) : null;
    $("journey").classList.toggle("lifting", lifted !== null);
    for (const item of document.querySelectorAll<HTMLElement>(".step")) {
      item.classList.toggle("lifted", item === lifted);
      item.style.transform = item === lifted ? "scale(" + LIFT + ")" : "";
    }
  };
  /**
   * Resolves just after the next token is written, or after the limit. Without the cache a pass ends in its one long
   * kernel, the logits of every row, and the browser cannot draw while it runs: a move that starts here has the longest clear run.
   */
  const afterToken = async (limit = 1500) => {
    const written = () => api.run()?.generated ?? 0;
    const from = written();
    for (let waited = 0; waited < limit && written() === from; waited += 20) await sleep(20);
  };

  /** Glides the pointer to a control, presses it, and runs what the press does. */
  const press = async (control: HTMLElement, action: () => void, glide = 1000) => {
    const at = place(control);
    let x = at.x + at.w / 2;
    let y = at.y + at.h / 2 + 2;
    if (lifted?.contains(control)) {
      // A lifted step is drawn larger about a point on its bottom edge; the pointer goes where the control is drawn.
      const box = place(lifted);
      const originX = box.x + box.w * (lifted.matches(":first-child") ? 0 : lifted.matches(":last-child") ? 1 : 0.5);
      const originY = box.y + box.h;
      x = originX + LIFT * (x - originX);
      y = originY + LIFT * (y - originY);
    }
    pointer.style.transitionDuration = glide - 100 + "ms, 300ms";
    pointer.style.transform = "translate(" + x.toFixed(1) + "px, " + y.toFixed(1) + "px)";
    pointer.classList.add("shown");
    await sleep(glide);
    pointer.classList.remove("press");
    void pointer.offsetWidth;
    pointer.classList.add("press");
    await sleep(160);
    action();
  };
  /** Moves the camera to a step of the journey, then presses a control in it. */
  /** One switch of the journey: the whole page stays in frame with the text and the number lit, the step is lifted, and the pointer presses it. */
  const flip = async (step: string, control: HTMLElement, action: () => void, slowModel = false) => {
    if (slowModel) await afterToken();
    frame(null);
    spotlight(["text-card", "meter", "journey"]);
    lift(step);
    await sleep(slowModel ? 550 : 900);
    if (slowModel) await afterToken();
    await press(control, action, slowModel ? 550 : 1000);
  };
  const choice = (group: string, value: string) => $(group).querySelector<HTMLElement>('[data-value="' + value + '"]')!;

  const showCard = (html: string, centred = false) => {
    $("card-inner").classList.toggle("centred", centred);
    $("card-inner").innerHTML = html;
    card.classList.add("shown");
    card.setAttribute("aria-hidden", "false");
  };
  const hideCard = () => {
    card.classList.remove("shown", "active");
    card.setAttribute("aria-hidden", "true");
  };
  // Where the page's writing stood when each beat began.
  let marks: { beat: string; generation: number; tokens: number }[] = [];
  const written = () => {
    const all = api.generations();
    return { generation: all.length - 1, tokens: all.at(-1)?.ids.length ?? 0 };
  };
  /** The text each beat showed: the prompt of a generation that began in it, and the tokens written during it. A recording keeps it, so what a video shows can be read. */
  const transcript = () => {
    const all = api.generations();
    const ends = [...marks.slice(1), { beat: "", ...written() }];
    return marks.map((mark, i) => {
      const parts: { prompt?: string; text: string }[] = [];
      for (let g = Math.max(0, mark.generation); g <= ends[i].generation; g++) {
        const from = g === mark.generation ? mark.tokens : 0;
        const to = g === ends[i].generation ? ends[i].tokens : all[g].ids.length;
        if (to <= from && from > 0) continue;
        const cuts = [from, ...all[g].fresh.filter((at) => at > from && at < to), to];
        const text = cuts.slice(1).map((cut, k) => api.decode(all[g].ids.slice(cuts[k], cut))).join("\n[a fresh continuation of the prompt]\n");
        parts.push(from === 0 ? { prompt: all[g].prompt, text } : { text });
      }
      return { beat: mark.beat, parts };
    });
  };
  const beat = (name: string) => {
    marks.push({ beat: name, ...written() });
    state.beat = name;
  };
  const note = (name: string) => {
    state.results[name] = api.live().typical;
  };
  const brand = '<p class="eyebrow"><i></i>GPT-2 small on WebGPU</p>';

  async function script() {
    const results = state.results;
    const quiet = { quiet: true };
    const hidePointer = () => pointer.classList.remove("shown");
    api.closeDrawer();
    await api.stop();
    api.choose(BASELINE_OPTIONS, false, quiet);
    wide();
    const strip = place($("journey"));
    pointer.style.transform = "translate(" + (strip.x + strip.w / 2).toFixed(1) + "px, " + (strip.y - 40).toFixed(1) + "px)";

    beat("title");
    showCard(brand + "<h2>A language model, running in this browser tab.</h2>" + '<p class="sub">GPT-2 small on an inference engine written from scratch in TypeScript and WebGPU. Then made faster, one switch at a time.</p>', true);
    api.configure(PROSE);
    await sleep(4400);

    // The naive baseline: the whole page, then the text and the number alone, crawling.
    beat("baseline");
    api.narrate("Where it starts · the naive baseline", "The simplest version that works. To write one more token, it reruns the whole text.");
    hideCard();
    await sleep(700);
    api.start();
    await sleep(3600);
    heroes();
    await sleep(3700);
    note("baseline");

    // Step 1: the KV cache. The text is in frame when it takes off. The model is still slow, so the moves keep clear of its long kernel.
    beat("kv-cache");
    await flip(
      "step-kv",
      $("kv-cache"),
      () => {
        api.narrate("Step 1 · KV cache", "Keep what earlier tokens already computed. Now a new token runs one row, not the whole text.");
        api.choose({ kvCache: true }, undefined, quiet);
      },
      true,
    );
    await sleep(350);
    await press($("logits-last"), () => api.choose({ logits: "last" }, undefined, { quiet: true, keep: true }));
    await sleep(900);
    hidePointer();
    heroes();
    await sleep(4700);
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
    hidePointer();
    close();
    await sleep(4300);
    note("matmul");

    // Step 3: layernorm and attention.
    beat("others");
    await flip("step-others", $("others"), () => {
      api.narrate("Step 3 · Layernorm and attention", "Give layernorm and attention the same treatment. What is left is mostly reading weights from memory.");
      api.choose({ others: "fast" }, undefined, quiet);
    });
    await sleep(700);
    hidePointer();
    close();
    await sleep(4200);
    note("others");

    // The roofline: memory is now the limit. The camera is already on the gauge.
    beat("gauge");
    api.narrate("Why it stops here", "Every token reads " + api.live().megabytes.toFixed(0) + " MB of weights, and the bar shows how close the GPU already is to the fastest it can read. Memory is the limit.");
    await sleep(5600);

    // Step 4: smaller weights. What changes is on the gauge: fewer bytes per token, and the bar falls while the number rises.
    beat("precision");
    await flip("step-precision", choice("precision", "fp16"), () => {
      api.narrate("Step 4 · Smaller weights", "So store the weights in half the bytes. Each token has half as much to read: the number rises while the bar falls.");
      api.choose({ precision: "fp16" }, undefined, quiet);
    });
    await sleep(700);
    hidePointer();
    close();
    await sleep(4700);
    note("fp16");
    await flip("step-precision", choice("precision", "int8-mixed"), () => {
      api.narrate("Step 4 · Smaller weights", "A third of the bytes: 8-bit matrices and a 16-bit token table. 98% of next-token choices stay the same.");
      api.choose({ precision: "int8-mixed" }, undefined, { quiet: true, keep: true });
    });
    await sleep(700);
    hidePointer();
    close();
    await sleep(4500);
    note("mixed");

    // Step 5: speculative decoding, on text that repeats.
    beat("speculative-code");
    await api.stop();
    wide();
    api.configure(CODE);
    api.narrate("Step 5 · Speculative decoding", "One more idea. When text repeats, guess the next few tokens by copying, and check the whole guess in one pass.");
    api.start();
    await sleep(3400);
    note("codeOff");
    await flip("step-speculate", $("speculate"), () => api.choose({}, true, quiet));
    await sleep(700);
    hidePointer();
    heroes();
    await sleep(2200);
    api.narrate("Step 5 · Speculative decoding", "Tinted tokens were guessed and accepted. The text is exactly the same; it takes fewer passes.", true);
    await sleep(3400);
    close();
    await sleep(3400);
    note("codeOn");

    // And on prose, where there is little to copy: the closing wide shot, with every step on.
    beat("speculative-prose");
    await api.stop();
    wide();
    api.configure({ ...PROSE, seed: 7 });
    api.narrate("Step 5 · On ordinary prose", "Prose rarely repeats, so there is almost nothing to copy. It drafts very little, and the speed stays where it was.");
    api.start();
    await sleep(7200);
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
        '<p class="again"><button class="button primary" id="card-close">Back to the demo</button></p>',
    );
    $("card-close").addEventListener("click", hideCard);
    // The way back appears when the pointer moves, so the card a recording ends on is clean. Escape closes it too.
    card.addEventListener("pointermove", () => card.classList.add("active"), { once: true });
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
    state.transcript = [];
    marks = [];
    const saved = api.settings();
    api.setTouring(true);
    try {
      await script();
      state.transcript = transcript();
      state.state = "done";
    } catch (error) {
      await api.stop();
      hideCard();
      state.state = "stopped";
      if (!(error instanceof Stopped)) throw error;
      api.narrate("The tour was stopped", "The switches are where the tour left them. Flip any of them, or type your own prompt.");
    } finally {
      pointer.classList.remove("shown");
      wide();
      api.configure(saved);
      api.setTouring(false);
      playing = false;
    }
  }

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !playing) hideCard();
  });

  return {
    play,
    playing: () => playing,
    stop: () => {
      stopped = true;
      wake?.();
    },
  };
}
