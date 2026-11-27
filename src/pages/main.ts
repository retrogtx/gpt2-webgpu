import { Engine, type EngineOptions } from "../engine/engine.ts";
import { generate } from "../engine/generate.ts";
import { MATMUL_KERNELS, MATMUL_LABELS, type MatmulName } from "../engine/matmul.ts";
import { requestGpu, WebGpuUnavailable } from "../gpu/device.ts";
import { loadModel } from "../model/gpt2.ts";
import { PRECISION_LABELS, PRECISIONS, type Precision } from "../model/quantize.ts";
import { decode, encode, END_OF_TEXT } from "../tokenizer.ts";
import { escapeHtml, gpuPanel } from "./gpu-panel.ts";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $<HTMLParagraphElement>("status");
const output = $<HTMLDivElement>("output");
const generateButton = $<HTMLButtonElement>("generate");
const stopButton = $<HTMLButtonElement>("stop");
const number = (id: string) => Number($<HTMLInputElement>(id).value);

function fail(error: unknown) {
  const message = error instanceof Error ? error.message : String(error);
  status.className = "error";
  status.textContent = error instanceof WebGpuUnavailable ? `WebGPU is not available. ${message}` : message;
  console.error(error);
}

async function main() {
  const { device, report } = await requestGpu();
  $("gpu").innerHTML = gpuPanel(report);
  device.lost.then((info) => fail(new Error(`The GPU device was lost: ${info.message}`)));
  device.addEventListener("uncapturederror", (event) => fail(new Error(event.error.message)));

  const weights = await loadModel(device, undefined, (received, total) => {
    status.textContent = `Loading weights: ${(received / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`;
  });
  for (const id of ["matmul", "matvec"]) {
    for (const name of Object.keys(MATMUL_KERNELS) as MatmulName[]) $<HTMLSelectElement>(id).add(new Option(MATMUL_LABELS[name], name));
  }
  for (const precision of PRECISIONS) $<HTMLSelectElement>("precision").add(new Option(PRECISION_LABELS[precision], precision));
  const options = (): EngineOptions => ({
    matmul: $<HTMLSelectElement>("matmul").value as MatmulName,
    matvec: $<HTMLSelectElement>("matvec").value as MatmulName,
    others: $<HTMLInputElement>("others").checked ? "fast" : "naive",
    logits: $<HTMLSelectElement>("logits").value as EngineOptions["logits"],
    kvCache: $<HTMLInputElement>("kv-cache").checked,
    precision: $<HTMLSelectElement>("precision").value as Precision,
  });
  const engine = await Engine.create(device, weights, options());
  status.textContent = `Ready. ${(weights.bytes / 1e6).toFixed(0)} MB of fp32 weights on the GPU.`;
  generateButton.disabled = false;

  // Finished runs, in the order of the list on the page, so a run can be compared with an earlier one of the same prompt and settings.
  const finished: { key: string; ids: number[] }[] = [];
  let abort: AbortController | null = null;
  stopButton.addEventListener("click", () => abort?.abort());
  generateButton.addEventListener("click", async () => {
    const promptText = $<HTMLTextAreaElement>("prompt").value;
    const prompt = encode(promptText);
    if (prompt.length === 0) return fail(new Error("Type a prompt first."));
    if (prompt.length >= engine.maxTokens) return fail(new Error(`The prompt is ${prompt.length} tokens; the model holds ${engine.maxTokens}.`));
    abort = new AbortController();
    generateButton.disabled = true;
    stopButton.disabled = false;
    status.className = "";
    try {
      const wanted = options();
      if (wanted.precision !== engine.options.precision && wanted.precision !== "fp32") status.textContent = "Quantizing the weights to " + wanted.precision + "…";
      await engine.setOptions(wanted);
      // Untimed: the first dispatch of a pipeline pays one-off costs, and these two passes take them
      // for both the many-row and the one-row kernels before the clock starts.
      status.textContent = "Warming up the kernels…";
      await engine.forward([0, 0]);
      await engine.forward([0]);
      engine.reset();
      status.textContent = `Generating from a ${prompt.length}-token prompt…`;
      output.innerHTML = `<span class="muted">${escapeHtml(promptText)}</span><span id="generated"></span>`;
      const generated = $<HTMLSpanElement>("generated");
      const ids: number[] = [];
      const start = performance.now();
      const run = generate(engine, prompt, {
        maxNewTokens: number("max-tokens"),
        temperature: number("temperature"),
        topK: number("top-k"),
        seed: number("seed"),
        stopAtEndOfText: true,
        signal: abort.signal,
      });
      let prefillMs = 0;
      let decodeRate = 0;
      for await (const token of run) {
        ids.push(token.id);
        if (token.phase === "prefill") {
          prefillMs = token.ms;
          $("prefill-ms").textContent = prefillMs.toFixed(0);
          $("decode-rate").textContent = "–";
        } else {
          decodeRate = (ids.length - 1) / ((performance.now() - start - prefillMs) / 1000);
          $("decode-rate").textContent = decodeRate.toFixed(2);
        }
        // Decoding the whole continuation each time keeps characters that span several tokens intact.
        // The end-of-text token stops the run; it is counted but not shown.
        generated.textContent = decode(ids.filter((id) => id !== END_OF_TEXT));
        const seconds = (performance.now() - start) / 1000;
        $("rate").textContent = (ids.length / seconds).toFixed(2);
        $("last-ms").textContent = token.ms.toFixed(0);
        $("count").textContent = String(ids.length);
        $("seq-len").textContent = String(token.seqLen + 1);
      }
      const seconds = (performance.now() - start) / 1000;
      status.textContent = `${abort.signal.aborted ? "Stopped" : "Done"}: ${ids.length} tokens in ${seconds.toFixed(2)} s (${(ids.length / seconds).toFixed(2)} tokens/sec).`;
      const used = engine.options;
      const key = JSON.stringify([promptText, number("max-tokens"), number("temperature"), number("top-k"), number("seed")]);
      const earlier = finished.findIndex((run) => run.key === key);
      let shared = ids.length;
      if (earlier !== -1) {
        const first = ids.findIndex((id, i) => id !== finished[earlier].ids[i]);
        shared = first === -1 ? ids.length : first;
      }
      finished.push({ key, ids });
      const item = document.createElement("li");
      const copies = engine.transposedBytes ? " (+" + (engine.transposedBytes / 1e6).toFixed(0) + " MB transposed weights)" : "";
      item.textContent = "prefill " + prefillMs.toFixed(0) + " ms (" + prompt.length + " tokens, matmul " + used.matmul + ") | decode " + decodeRate.toFixed(2) + " tokens/sec (" + (ids.length - 1) + " tokens, matmul " + (used.kvCache ? used.matvec : used.matmul) + copies + ") | KV cache " + (used.kvCache ? "ON" : "off") + ", logits " + used.logits + ", layernorm and attention " + used.others + " | weights " + used.precision + " (" + (engine.weightBytes / 1e6).toFixed(0) + " MB)" + (earlier === -1 ? "" : " | first " + shared + " of " + ids.length + " tokens identical to run " + (earlier + 1));
      // The run's text, with everything from the first token that differs from the earlier run marked.
      const runText = document.createElement("div");
      runText.className = "run-text";
      const visible = ids.filter((id) => id !== END_OF_TEXT);
      const sharedText = decode(visible.slice(0, shared));
      runText.append(sharedText);
      if (shared < ids.length) {
        const differs = document.createElement("mark");
        differs.textContent = decode(visible).slice(sharedText.length);
        runText.append(differs);
      }
      item.append(runText);
      $("history").append(item);
    } catch (error) {
      fail(error);
    } finally {
      generateButton.disabled = false;
      stopButton.disabled = true;
    }
  });
}

main().catch(fail);
