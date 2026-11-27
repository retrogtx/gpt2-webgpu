import type { Gpt2Weights } from "../model/gpt2.ts";
import addWgsl from "./kernels/add.wgsl?raw";
import attentionMixWgsl from "./kernels/attention_mix.wgsl?raw";
import attentionMixCachedWgsl from "./kernels/attention_mix_cached.wgsl?raw";
import attentionMixBlockedWgsl from "./kernels/attention_mix_blocked.wgsl?raw";
import attentionMixSplitWgsl from "./kernels/attention_mix_split.wgsl?raw";
import attentionScoresWgsl from "./kernels/attention_scores.wgsl?raw";
import attentionScoresBlockedWgsl from "./kernels/attention_scores_blocked.wgsl?raw";
import attentionScoresCachedWgsl from "./kernels/attention_scores_cached.wgsl?raw";
import embeddingWgsl from "./kernels/embedding.wgsl?raw";
import geluWgsl from "./kernels/gelu.wgsl?raw";
import kvAppendWgsl from "./kernels/kv_append.wgsl?raw";
import layernormWgsl from "./kernels/layernorm.wgsl?raw";
import layernormParallelWgsl from "./kernels/layernorm_parallel.wgsl?raw";
import softmaxWgsl from "./kernels/softmax.wgsl?raw";
import softmaxParallelWgsl from "./kernels/softmax_parallel.wgsl?raw";
import transposeWgsl from "./kernels/transpose.wgsl?raw";
import { digest, quantize, STORAGE, type Precision, type Storage } from "../model/quantize.ts";
import { MATMUL_KERNELS, type MatmulKernel, type MatmulName } from "./matmul.ts";
import { embeddingForPrecision, matmulForPrecision } from "./precision.ts";

/**
 * Runtime switches. The defaults are the naive baseline, and every optimization a later
 * stage adds is another value here, so before and after are measurable in one build.
 */
export interface EngineOptions {
  /** The matmul kernel for passes over more than one row: a prefill, and every pass without the KV cache. */
  matmul: MatmulName;
  /** The matmul kernel for passes over exactly one row: a decode step with the KV cache. */
  matvec: MatmulName;
  /**
   * The kernels that are not matmuls: layernorm and attention's scores, softmax, and mix.
   * "naive": one invocation walks a whole row (layernorm, softmax) or every position (mix),
   * and scores are one invocation per element. "fast": a workgroup shares each row of
   * layernorm and softmax; the mix is shared the same way for one row and blocked like the
   * blocked matmul for many; scores are blocked for many rows.
   */
  others: "naive" | "fast";
  /**
   * "all" computes logits for every row a pass processes, as a plain forward pass does.
   * "last" computes them only for the final row, the only one generation reads.
   */
  logits: "all" | "last";
  /**
   * Off: every new token reruns the whole sequence (`forward`). On: generation keeps each
   * layer's keys and values and runs only the new token's row (`extend`).
   */
  kvCache: boolean;
  /**
   * How the matmul weights are stored on the GPU and read by the kernels: the 48 block
   * matrices and the token table, which is both the embedding and the output head. "fp32"
   * is the checkpoint as it is. The others are quantized copies, made from the fp32 weights
   * when the precision is selected, and need the blocked or split kernels. Activations and
   * arithmetic are fp32 at every setting.
   */
  precision: Precision;
}

export const BASELINE_OPTIONS: EngineOptions = { matmul: "naive", matvec: "naive", others: "naive", logits: "all", kvCache: false, precision: "fp32" };

/** The matmul kernels that can read quantized weights: the ones that load them as vec4s in the stored layout. */
export const QUANTIZED_KERNELS: MatmulName[] = ["blocked", "split"];

export interface TracedTensor {
  shape: number[];
  data: Float32Array;
}

export interface RunOptions {
  /** Copy every kernel's output off the GPU and return it by name. */
  trace?: boolean;
  /** Time every kernel on the GPU with timestamp queries. Needs the timestamp-query feature. */
  profile?: boolean;
  /**
   * Encode every pass but dispatch zero workgroups, and leave the cache as it was. The
   * benchmark uses it to measure the fixed cost of a step: uniform writes, encoding,
   * submission, and the readback, with no kernel work.
   */
  skipCompute?: boolean;
  /**
   * Cached passes only. Run every row through the kernels a one-row pass uses, whatever the
   * number of rows, and return the logits of every row. Each row's arithmetic is then the
   * same as if it had been computed alone in its own pass, bit for bit, which is what lets
   * speculative decoding check several draft tokens in one pass and still emit exactly the
   * tokens that one-token steps would. At most MAX_ROWS_WITH_LOGITS rows.
   */
  everyRow?: boolean;
  /**
   * Hand the GPU the pass a few kernels at a time: submit this many kernels as one command
   * buffer and wait for them to finish before submitting the next. The kernels, their order,
   * and their buffers are the same, so the result is the same, bit for bit; the comparison
   * checks that. The demo page asks for it on slow many-row passes, which otherwise hold the
   * GPU until their token is done and leave the browser unable to draw a frame. Each wait
   * costs about a millisecond, so no benchmark sets it. Unset: the whole pass at once.
   */
  kernelsPerSubmit?: number;
}

/** What the demo page asks for on slow many-row passes: six kernels, about half a layer, at a time. */
export const DEMO_KERNELS_PER_SUBMIT = 6;

/** The most rows a pass can return logits for with everyRow: 32 rows of logits are 6.4 MB. */
export const MAX_ROWS_WITH_LOGITS = 32;

export interface ForwardResult {
  /** Logits for the last position, one per vocabulary entry. */
  logits: Float32Array;
  /** Logits for every row of the pass in order, when everyRow was requested. */
  rowLogits?: Float32Array[];
  /** Every intermediate tensor by name, when tracing was requested. */
  trace?: Map<string, TracedTensor>;
  /** GPU nanoseconds per kernel in execution order, when profiling was requested. */
  profile?: { name: string; ns: number }[];
  /** GPU nanoseconds from the start of the first kernel to the end of the last, when profiling. */
  gpuSpanNs?: number;
  /** Wall-clock split of this call: JavaScript up to and including submit, then waiting for the readback. */
  cpu: { encodeMs: number; waitMs: number };
}

// Workgroup sizes, matching @workgroup_size in the kernels.
const GRID = 8; // 2D kernels: one invocation per output element
const ROWS = 64; // one invocation per row
const FLAT = 256; // elementwise kernels
const MIX_ITEMS = 4; // attention_mix_split: groups of 4 outputs per workgroup

// Every step is described for `count` rows that sit at sequence positions
// start .. start + count - 1. A full forward pass is start = 0, count = sequence length.
interface ComputeStep {
  kind: "compute";
  name: string;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  paramsBuffer: GPUBuffer;
  params: (count: number, start: number) => Uint32Array<ArrayBuffer>;
  workgroups: (count: number, start: number) => [number, number, number];
  /** Used in place of the four fields above when the pass has exactly one row. */
  oneRow?: Pick<ComputeStep, "pipeline" | "bindGroup" | "params" | "workgroups">;
  output: GPUBuffer;
  /** Shape of the output for tracing, or null when the output is not a tensor of its own (cache appends). */
  shape: ((count: number, start: number) => number[]) | null;
}

/** Copies the last row of one buffer to the start of another. */
interface CopyLastRowStep {
  kind: "copyLastRow";
  source: GPUBuffer;
  target: GPUBuffer;
  width: number;
}

type Step = ComputeStep | CopyLastRowStep;

/** One kernel's way of doing a step: its pipeline, its inputs in binding order, its params, and its dispatch. */
interface Variant {
  pipeline: GPUComputePipeline;
  inputs: GPUBuffer[];
  params: (count: number, start: number) => number[];
  workgroups: ComputeStep["workgroups"];
}

interface Plan {
  steps: Step[];
  logits: GPUBuffer;
  /** In the cached plan: the output head over every row with the one-row kernel, for everyRow passes. */
  rowLogits?: ComputeStep;
  /** The count and start the params buffers currently hold. */
  paramsWrittenFor: string;
}

const f32Bits = (value: number) => new Uint32Array(new Float32Array([value]).buffer)[0];
const groups = (count: number, size: number) => Math.ceil(count / size);

export class Engine {
  readonly device: GPUDevice;
  readonly weights: Gpt2Weights;
  readonly maxTokens: number;
  private optionsValue: EngineOptions;
  private pipelines = new Map<string, GPUComputePipeline>();
  private scratch = new Map<string, GPUBuffer>();
  /** (n, k) copies of block weight matrices, by the stored matrix they were made from. */
  private transposedCopies = new Map<GPUBuffer, GPUBuffer>();
  /** Quantized copies of the matmul weights: for each way of storing them, by the fp32 buffer each was made from. */
  private quantizedCopies = new Map<Storage, Map<GPUBuffer, { data: GPUBuffer; scale: GPUBuffer | null }>>();
  private quantizeMsValue = 0;
  /** Both plans for every set of options built so far, so returning to earlier settings costs nothing. */
  private plans = new Map<string, { full: Plan; cached: Plan }>();
  /**
   * Keep every quantized copy made so far, not only the selected precision's, so that
   * switching precision is immediate. The price is their GPU memory: 247 MB for fp16 and
   * 124 MB for int8, beside the 498 MB of fp32.
   */
  retainQuantized = false;
  private full!: Plan;
  private cached!: Plan;
  private cachedLengthValue = 0;
  private tokens: GPUBuffer;
  private readback: GPUBuffer;
  private rowsReadback: GPUBuffer;
  private zeroBias: GPUBuffer;
  private busy = false;

  private constructor(device: GPUDevice, weights: Gpt2Weights, options: EngineOptions, maxTokens: number) {
    this.device = device;
    this.weights = weights;
    this.optionsValue = options;
    this.maxTokens = maxTokens;
    const { vocabSize } = weights.config;
    this.tokens = device.createBuffer({ label: "tokens", size: maxTokens * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.readback = device.createBuffer({ label: "logits readback", size: vocabSize * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.rowsReadback = device.createBuffer({ label: "logits readback, every row", size: MAX_ROWS_WITH_LOGITS * vocabSize * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // The output head has no bias, so it runs through the same matmul kernel with a bias of zeros.
    this.zeroBias = device.createBuffer({ label: "zero bias", size: vocabSize * 4, usage: GPUBufferUsage.STORAGE });
  }

  /**
   * Scratch buffers are allocated once for `maxTokens` positions and reused by every block
   * and every pass; only the row count and position in each kernel's params change.
   */
  static async create(device: GPUDevice, weights: Gpt2Weights, options: EngineOptions = BASELINE_OPTIONS, maxTokens = weights.config.nPositions): Promise<Engine> {
    if (maxTokens > weights.config.nPositions) throw new Error(`maxTokens ${maxTokens} exceeds the model's ${weights.config.nPositions} positions`);
    const engine = new Engine(device, weights, options, maxTokens);
    engine.validate(options);
    await engine.build();
    return engine;
  }

  get options(): EngineOptions {
    return this.optionsValue;
  }

  /**
   * Switches kernels or strategy. Takes effect on the next pass and empties the KV cache,
   * unless keepCache is set. The cache holds keys and values: they are the same, up to
   * rounding, whichever kernels computed them, but not across weight precisions, so a caller
   * that keeps the cache answers for that.
   */
  async setOptions(options: EngineOptions, keepCache = false): Promise<void> {
    if (this.busy) throw new Error("setOptions called during a pass");
    this.validate(options);
    this.optionsValue = options;
    const cached = this.cachedLengthValue;
    await this.build();
    if (keepCache) this.cachedLengthValue = cached;
  }

  private validate(options: EngineOptions): void {
    if (options.precision === "fp32") return;
    const unsupported = [options.matmul, options.matvec].find((name) => !QUANTIZED_KERNELS.includes(name));
    if (unsupported) throw new Error("Precision " + options.precision + " needs the blocked or split matmul kernels; " + unsupported + " reads fp32 weights only");
    const storages = Object.values(STORAGE[options.precision]);
    if (storages.includes("fp16") && !this.device.features.has("shader-f16")) throw new Error("fp16 weights need the WebGPU shader-f16 feature, which this device does not have");
    if (storages.some((storage) => storage.startsWith("int8")) && !navigator.gpu.wgslLanguageFeatures.has("packed_4x8_integer_dot_product")) {
      throw new Error("int8 weights need WGSL's packed 4x8 integer builtins (unpack4xI8), which this browser does not have");
    }
  }

  /** Milliseconds the last quantization took: reading the fp32 weights back, quantizing them, uploading. */
  get quantizeMs(): number {
    return this.quantizeMsValue;
  }

  /** Bytes of GPU memory held by every quantized copy; zero when only fp32 has been used. The fp32 weights stay resident beside them. */
  get quantizedBytes(): number {
    return [...this.quantizedCopies.values()].flatMap((copies) => [...copies.values()]).reduce((total, copy) => total + copy.data.size + (copy.scale?.size ?? 0), 0);
  }

  /** The matrices a matmul reads, each with how the selected precision stores it. */
  private matrices(): { weight: GPUBuffer; rows: number; cols: number; outputsAre: "columns" | "rows"; storage: Storage }[] {
    const { nEmbd: c, vocabSize } = this.weights.config;
    const { blocks, table } = STORAGE[this.options.precision];
    // Conv1D weights are (in, out), so one output's weights are a column; the table is (vocab, n_embd), one output per row.
    const block = (weight: GPUBuffer, rows: number, cols: number) => ({ weight, rows, cols, outputsAre: "columns" as const, storage: blocks });
    return [
      { weight: this.weights.wte, rows: vocabSize, cols: c, outputsAre: "rows", storage: table },
      ...this.weights.blocks.flatMap((b) => [block(b.attnWeight, c, 3 * c), block(b.attnProjWeight, c, c), block(b.fcWeight, c, 4 * c), block(b.mlpProjWeight, 4 * c, c)]),
    ];
  }

  /** The selected precision's copy of a weight buffer, if it reads one. */
  private copyOf(weight: GPUBuffer) {
    const { blocks, table } = STORAGE[this.options.precision];
    return this.quantizedCopies.get(weight === this.weights.wte ? table : blocks)?.get(weight);
  }

  /** Bytes of weights the kernels read at the selected precision: the model's size on the GPU if only this precision were kept. */
  get weightBytes(): number {
    return this.matrices().reduce((bytes, { weight }) => bytes + this.storedBytes(weight) - weight.size, this.weights.bytes);
  }

  /** Bytes the kernels read for one of the model's weight buffers at the selected precision, scales included. */
  storedBytes(weight: GPUBuffer): number {
    const copy = this.copyOf(weight);
    return copy ? copy.data.size + (copy.scale?.size ?? 0) : weight.size;
  }

  /**
   * SHA-256 of every quantized matrix as it sits on the GPU, by tensor name: the digest
   * python/quantize.py records, so the comparison can tell that both sides run the same weights.
   */
  async quantizedDigests(): Promise<Record<string, string>> {
    const digests: Record<string, string> = {};
    for (const { weight } of this.matrices()) {
      const copy = this.copyOf(weight);
      if (copy) digests[weight.label] = await digest({ data: new Uint8Array(await this.read(copy.data)), scale: copy.scale && new Float32Array(await this.read(copy.scale)) });
    }
    return digests;
  }

  private async read(buffer: GPUBuffer): Promise<ArrayBuffer> {
    const staging = this.device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = staging.getMappedRange().slice(0);
    staging.destroy();
    return bytes;
  }

  /**
   * Makes the copies of the matmul weights the selected precision reads and does not have
   * yet. The checkpoint file is not kept after loading, so the fp32 values are read back from
   * the GPU, quantized here, and uploaded as new buffers.
   */
  private async quantizeWeights(): Promise<void> {
    const { device } = this;
    const missing = this.matrices().filter(({ weight, storage }) => storage !== "fp32" && !this.quantizedCopies.get(storage)?.has(weight));
    if (missing.length === 0) return;
    const began = performance.now();
    const upload = (label: string, bytes: Uint8Array<ArrayBuffer>) => {
      const buffer = device.createBuffer({ label, size: bytes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, bytes);
      return buffer;
    };
    for (const { weight, rows, cols, outputsAre, storage } of missing) {
      const { data, scale } = quantize(new Float32Array(await this.read(weight)), rows, cols, outputsAre, storage as Exclude<Storage, "fp32">);
      if (!this.quantizedCopies.has(storage)) this.quantizedCopies.set(storage, new Map());
      this.quantizedCopies.get(storage)!.set(weight, { data: upload(weight.label + " " + storage, data), scale: scale && upload(weight.label + " " + storage + " scale", new Uint8Array(scale.buffer)) });
    }
    await device.queue.onSubmittedWorkDone();
    this.quantizeMsValue = performance.now() - began;
  }

  /** Bytes of GPU memory held by transposed copies of the weights; zero unless a selected kernel needs them. */
  get transposedBytes(): number {
    return [...this.transposedCopies.values()].reduce((total, buffer) => total + buffer.size, 0);
  }

  /** How many positions the KV cache holds. */
  get cachedLength(): number {
    return this.cachedLengthValue;
  }

  /** Empties the KV cache, so the next `extend` starts a new sequence. */
  reset(): void {
    this.cachedLengthValue = 0;
  }

  /**
   * Forgets every cached position from `length` on. The rows stay in the buffers and are
   * overwritten by the next `extend`; nothing reads past the cached length. Speculative
   * decoding uses it to drop the draft tokens the model did not agree with.
   */
  rollback(length: number): void {
    if (!Number.isInteger(length) || length < 0 || length > this.cachedLengthValue) throw new Error("Cannot roll the cache back to " + length + "; it holds " + this.cachedLengthValue);
    this.cachedLengthValue = length;
  }

  private async pipeline(name: string, code: string): Promise<GPUComputePipeline> {
    let pipeline = this.pipelines.get(name);
    if (!pipeline) {
      const module = this.device.createShaderModule({ label: name, code });
      pipeline = await this.device.createComputePipelineAsync({ label: name, layout: "auto", compute: { module, entryPoint: "main" } });
      this.pipelines.set(name, pipeline);
    }
    return pipeline;
  }

  private buffer(name: string, elementsPerToken: number, tokens = this.maxTokens): GPUBuffer {
    let buffer = this.scratch.get(name);
    if (!buffer) {
      const size = elementsPerToken * tokens * 4;
      if (size > this.device.limits.maxStorageBufferBindingSize) {
        throw new Error(`Scratch buffer ${name} needs ${size} bytes; this device binds at most ${this.device.limits.maxStorageBufferBindingSize}. Lower maxTokens.`);
      }
      buffer = this.device.createBuffer({ label: name, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.scratch.set(name, buffer);
    }
    return buffer;
  }

  private async build(): Promise<void> {
    // Copies the new settings do not read are released, and with them every plan, since a plan's bind groups may hold them.
    let released = false;
    if (this.transposedCopies.size > 0 && ![this.options.matmul, this.options.matvec].some((name) => MATMUL_KERNELS[name].weights === "transposed")) {
      for (const buffer of this.transposedCopies.values()) buffer.destroy();
      this.transposedCopies.clear();
      released = true;
    }
    const reads = new Map(this.matrices().map(({ weight, storage }) => [weight, storage]));
    for (const [storage, copies] of this.quantizedCopies) {
      for (const [weight, copy] of copies) {
        if (this.retainQuantized || reads.get(weight) === storage) continue;
        copy.data.destroy();
        copy.scale?.destroy();
        copies.delete(weight);
        released = true;
      }
    }
    if (released) {
      for (const plan of [...this.plans.values()].flatMap((both) => [both.full, both.cached])) {
        for (const step of plan.steps) if (step.kind === "compute") step.paramsBuffer.destroy();
      }
      this.plans.clear();
    }
    await this.quantizeWeights();
    const key = JSON.stringify(this.options);
    let plans = this.plans.get(key);
    if (!plans) {
      plans = { full: await this.buildPlan(false), cached: await this.buildPlan(true) };
      this.plans.set(key, plans);
    }
    this.full = plans.full;
    this.cached = plans.cached;
    this.cachedLengthValue = 0;
  }

  /** The (n, k) copy of a weight matrix stored (k, n), made on the GPU the first time it is asked for. */
  private transposed(weight: GPUBuffer, k: number, n: number, pipeline: GPUComputePipeline): GPUBuffer {
    let copy = this.transposedCopies.get(weight);
    if (!copy) {
      const { device } = this;
      copy = device.createBuffer({ label: weight.label + " transposed", size: weight.size, usage: GPUBufferUsage.STORAGE });
      const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(params, 0, new Uint32Array([k, n]));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass({ label: "transpose" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [params, weight, copy].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
      pass.dispatchWorkgroups(groups(n, GRID), groups(k, GRID));
      pass.end();
      device.queue.submit([encoder.finish()]);
      this.transposedCopies.set(weight, copy);
    }
    return copy;
  }

  /**
   * Lays out one pass as a list of kernel dispatches. The two plans differ only inside
   * attention: the full plan attends within the rows it just computed, and the cached plan
   * appends those rows' keys and values to a per-layer cache and attends over the cache.
   */
  private async buildPlan(useCache: boolean): Promise<Plan> {
    const { device, weights } = this;
    const { nEmbd: c, nHead, nLayer, vocabSize, layerNormEps } = weights.config;
    const headDim = c / nHead;
    const max = this.maxTokens;

    const storage = STORAGE[this.options.precision];
    const embedding = await this.pipeline("embedding:" + storage.table, embeddingForPrecision(embeddingWgsl, storage.table));
    const fast = this.options.others === "fast";
    const layernorm = fast ? await this.pipeline("layernorm_parallel", layernormParallelWgsl) : await this.pipeline("layernorm", layernormWgsl);
    // The naive layernorm and softmax take one invocation per row, the parallel ones a workgroup per row.
    const perRow = (rows: number): [number, number, number] => (fast ? [1, rows, 1] : [groups(rows, ROWS), 1, 1]);
    const matmulFor = async (name: MatmulName, stored: Storage) => ({
      kernel: MATMUL_KERNELS[name] as MatmulKernel,
      pipeline: await this.pipeline("matmul:" + name + ":" + stored, matmulForPrecision(MATMUL_KERNELS[name].code, stored)),
    });
    const manyRows = await matmulFor(this.options.matmul, storage.blocks);
    const oneRow = await matmulFor(this.options.matvec, storage.blocks);
    // The output head reads the token table, which can be stored differently from the block matrices.
    const headManyRows = await matmulFor(this.options.matmul, storage.table);
    const headOneRow = await matmulFor(this.options.matvec, storage.table);
    // A weight and what follows it in a kernel's bindings: at fp32 the buffer itself and the bias;
    // quantized, the copy, the bias, and for int8 the scales.
    const stored = (weight: GPUBuffer, next: GPUBuffer) => {
      const copy = this.copyOf(weight);
      if (!copy) return [weight, next];
      return copy.scale ? [copy.data, next, copy.scale] : [copy.data, next];
    };
    const transpose = await this.pipeline("transpose", transposeWgsl);
    const gelu = await this.pipeline("gelu", geluWgsl);
    const add = await this.pipeline("add", addWgsl);
    const softmax = fast ? await this.pipeline("softmax_parallel", softmaxParallelWgsl) : await this.pipeline("softmax", softmaxWgsl);
    const scoresBlocked = await this.pipeline("attention_scores_blocked", attentionScoresBlockedWgsl);
    const mixBlocked = await this.pipeline("attention_mix_blocked", attentionMixBlockedWgsl);
    const mixSplit = await this.pipeline("attention_mix_split", attentionMixSplitWgsl);
    const scores = await this.pipeline("attention_scores", attentionScoresWgsl);
    const mix = await this.pipeline("attention_mix", attentionMixWgsl);
    const kvAppend = await this.pipeline("kv_append", kvAppendWgsl);
    const scoresCached = await this.pipeline("attention_scores_cached", attentionScoresCachedWgsl);
    const mixCached = await this.pipeline("attention_mix_cached", attentionMixCachedWgsl);

    const x = this.buffer("x", c);
    const xMid = this.buffer("x_mid", c);
    const normed = this.buffer("normed", c);
    const qkv = this.buffer("qkv", 3 * c);
    const attnScores = this.buffer("attn_scores", nHead * max);
    const attnProbs = this.buffer("attn_probs", nHead * max);
    const mixed = this.buffer("attn_mixed", c);
    const attnOut = this.buffer("attn_out", c);
    const fc = this.buffer("mlp_fc", 4 * c);
    const act = this.buffer("mlp_act", 4 * c);
    const mlpOut = this.buffer("mlp_out", c);

    const steps: Step[] = [];
    const compute = (
      name: string,
      pipeline: GPUComputePipeline,
      inputs: GPUBuffer[],
      output: GPUBuffer,
      params: (count: number, start: number) => number[],
      workgroups: ComputeStep["workgroups"],
      shape: ComputeStep["shape"],
      oneRowVariant?: Variant,
    ) => {
      const paramsBuffer = device.createBuffer({ label: `${name} params`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bind = (stepPipeline: GPUComputePipeline, stepInputs: GPUBuffer[]) =>
        device.createBindGroup({
          label: name,
          layout: stepPipeline.getBindGroupLayout(0),
          entries: [paramsBuffer, ...stepInputs, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
      const pack = (values: (count: number, start: number) => number[]) => (count: number, start: number) => {
        const words = new Uint32Array(8);
        words.set(values(count, start));
        return words;
      };
      steps.push({
        kind: "compute",
        name,
        pipeline,
        bindGroup: bind(pipeline, inputs),
        paramsBuffer,
        params: pack(params),
        workgroups,
        oneRow: oneRowVariant && { pipeline: oneRowVariant.pipeline, bindGroup: bind(oneRowVariant.pipeline, oneRowVariant.inputs), params: pack(oneRowVariant.params), workgroups: oneRowVariant.workgroups },
        output,
        shape,
      });
    };
    // A matmul with one kernel for many rows and another for one row. nByK says how `weight` is laid out.
    const linear = (name: string, input: GPUBuffer, weight: GPUBuffer, bias: GPUBuffer, output: GPUBuffer, k: number, n: number, nByK = false) => {
      const variant = ({ kernel, pipeline }: typeof manyRows) => {
        const useCopy = !nByK && kernel.weights === "transposed";
        const layout = nByK || useCopy;
        return {
          pipeline,
          inputs: [input, ...(useCopy ? [this.transposed(weight, k, n, transpose), bias] : stored(weight, bias))],
          params: (t: number) => [t, k, n, layout ? 1 : 0],
          workgroups: (t: number): [number, number, number] => kernel.workgroups(t, k, n, layout),
        };
      };
      const many = variant(weight === weights.wte ? headManyRows : manyRows);
      compute(name, many.pipeline, many.inputs, output, many.params, many.workgroups, (t) => [t, n], variant(weight === weights.wte ? headOneRow : oneRow));
    };
    const norm = (name: string, input: GPUBuffer, weight: GPUBuffer, bias: GPUBuffer, output: GPUBuffer) =>
      compute(name, layernorm, [input, weight, bias], output, (t) => [t, c, f32Bits(layerNormEps)], perRow, (t) => [t, c]);
    const residual = (name: string, a: GPUBuffer, b: GPUBuffer, output: GPUBuffer) =>
      compute(name, add, [a, b], output, (t) => [t * c], (t) => [groups(t * c, FLAT), 1, 1], (t) => [t, c]);

    compute("emb", embedding, [this.tokens, ...stored(weights.wte, weights.wpe)], x, (t, start) => [t, c, start], (t) => [groups(c, GRID), groups(t, GRID), 1], (t) => [t, c]);

    for (let i = 0; i < nLayer; i++) {
      const b = weights.blocks[i];
      const p = `h.${i}`;
      norm(`${p}.ln_1`, x, b.ln1Weight, b.ln1Bias, normed);
      linear(`${p}.attn.c_attn`, normed, b.attnWeight, b.attnBias, qkv, c, 3 * c);
      // Where attention finds every position's key and value: in this layer's cache, one row
      // of key | value per position kept across calls, or in the projection it just computed.
      let source = qkv;
      if (useCache) {
        source = this.buffer(`kv.${i}`, 2 * c);
        compute(`${p}.attn.kv_append`, kvAppend, [qkv], source, (t, start) => [start, t, c], (t) => [groups(2 * c, GRID), groups(t, GRID), 1], null);
      }
      const rowStride = useCache ? 2 * c : 3 * c;
      const keyOffset = useCache ? 0 : c;
      const naiveScores: Variant = useCache
        ? { pipeline: scoresCached, inputs: [qkv, source], params: (t, start) => [t, start, nHead, headDim], workgroups: (t, start) => [groups(start + t, GRID), groups(t, GRID), nHead] }
        : { pipeline: scores, inputs: [qkv], params: (t) => [t, nHead, headDim], workgroups: (t) => [groups(t, GRID), groups(t, GRID), nHead] };
      const naiveMix: Variant = useCache
        ? { pipeline: mixCached, inputs: [attnProbs, source], params: (t, start) => [t, start, nHead, headDim], workgroups: (t) => [groups(c, GRID), groups(t, GRID), 1] }
        : { pipeline: mix, inputs: [attnProbs, source], params: (t) => [t, nHead, headDim], workgroups: (t) => [groups(c, GRID), groups(t, GRID), 1] };
      const probsShape = (t: number, start: number) => [nHead, t, start + t];
      // The fast kernels serve both plans, and there is one for many rows and one for one row.
      // With one row the naive scores kernel is already one short loop per invocation.
      const scoresMany: Variant = { pipeline: scoresBlocked, inputs: [qkv, source], params: (t, start) => [t, start, nHead, headDim, rowStride, keyOffset], workgroups: (t, start) => [groups(start + t, 4 * GRID), groups(t, 4 * GRID), nHead] };
      const mixParams = (t: number, start: number) => [t, start, nHead, headDim, rowStride, keyOffset + c];
      const mixMany: Variant = { pipeline: mixBlocked, inputs: [attnProbs, source], params: mixParams, workgroups: (t) => [groups(c / 4, GRID), groups(t, 4 * GRID), 1] };
      const mixOne: Variant = { pipeline: mixSplit, inputs: [attnProbs, source], params: mixParams, workgroups: (t) => [groups(c / 4, MIX_ITEMS), t, 1] };
      const step = (name: string, output: GPUBuffer, shape: ComputeStep["shape"], many: Variant, one?: Variant) => compute(name, many.pipeline, many.inputs, output, many.params, many.workgroups, shape, one);
      if (fast) step(`${p}.attn.scores`, attnScores, probsShape, scoresMany, naiveScores);
      else step(`${p}.attn.scores`, attnScores, probsShape, naiveScores);
      compute(`${p}.attn.probs`, softmax, [attnScores], attnProbs, (t, start) => [nHead * t, start + t, t], (t) => perRow(nHead * t), probsShape);
      if (fast) step(`${p}.attn.mix`, mixed, (t) => [t, c], mixMany, mixOne);
      else step(`${p}.attn.mix`, mixed, (t) => [t, c], naiveMix);
      linear(`${p}.attn`, mixed, b.attnProjWeight, b.attnProjBias, attnOut, c, c);
      residual(`${p}.resid_mid`, x, attnOut, xMid);
      norm(`${p}.ln_2`, xMid, b.ln2Weight, b.ln2Bias, normed);
      linear(`${p}.mlp.c_fc`, normed, b.fcWeight, b.fcBias, fc, c, 4 * c);
      compute(`${p}.mlp.act`, gelu, [fc], act, (t) => [t * 4 * c], (t) => [groups(t * 4 * c, FLAT), 1, 1], (t) => [t, 4 * c]);
      linear(`${p}.mlp`, act, b.mlpProjWeight, b.mlpProjBias, mlpOut, 4 * c, c);
      residual(p, xMid, mlpOut, x);
    }
    norm("ln_f", x, weights.lnFWeight, weights.lnFBias, normed);

    // The output head multiplies by the token embedding table, stored (vocab, n_embd).
    let logits: GPUBuffer;
    if (this.options.logits === "all") {
      logits = this.buffer("logits_all", vocabSize);
      linear("logits", normed, weights.wte, this.zeroBias, logits, c, vocabSize, true);
    } else {
      const lastRow = this.buffer("last_row", c, 1);
      logits = this.buffer("logits_last", vocabSize, 1);
      steps.push({ kind: "copyLastRow", source: normed, target: lastRow, width: c });
      compute("logits", headOneRow.pipeline, [lastRow, ...stored(weights.wte, this.zeroBias)], logits, () => [1, c, vocabSize, 1], () => headOneRow.kernel.workgroups(1, c, vocabSize, true), () => [1, vocabSize]);
    }
    if (!useCache) return { steps, logits, paramsWrittenFor: "" };
    // For everyRow passes: the head over every new row, through the kernel a one-row pass uses for it.
    const rowsOut = this.buffer("logits_rows", vocabSize, MAX_ROWS_WITH_LOGITS);
    compute("logits", headOneRow.pipeline, [normed, ...stored(weights.wte, this.zeroBias)], rowsOut, (t) => [t, c, vocabSize, 1], (t) => headOneRow.kernel.workgroups(t, c, vocabSize, true), (t) => [t, vocabSize]);
    return { steps, logits, rowLogits: steps.pop() as ComputeStep, paramsWrittenFor: "" };
  }

  /**
   * Runs the whole model over `tokens` and resolves once the last position's logits have
   * been read back, which is the point at which the GPU work is known to be finished.
   */
  async forward(tokens: ArrayLike<number>, options: RunOptions = {}): Promise<ForwardResult> {
    if (tokens.length < 1 || tokens.length > this.maxTokens) throw new Error(`Sequence length ${tokens.length} is outside 1..${this.maxTokens}`);
    return this.run(this.full, tokens, 0, options);
  }

  /**
   * The KV-cache path: runs only `newTokens`, which follow the `cachedLength` positions
   * already in the cache, and adds their keys and values to it. The first call after
   * `reset` is the prefill over the whole prompt; later calls pass one token each.
   * Resolves with the logits of the last new token.
   */
  async extend(newTokens: ArrayLike<number>, options: RunOptions = {}): Promise<ForwardResult> {
    const start = this.cachedLengthValue;
    if (newTokens.length < 1 || start + newTokens.length > this.maxTokens) {
      throw new Error(`Cannot add ${newTokens.length} tokens to a cache of ${start}; the limit is ${this.maxTokens}`);
    }
    if (options.everyRow && newTokens.length > MAX_ROWS_WITH_LOGITS) throw new Error("everyRow returns logits for at most " + MAX_ROWS_WITH_LOGITS + " rows; got " + newTokens.length);
    const result = await this.run(this.cached, newTokens, start, options);
    if (!options.skipCompute) this.cachedLengthValue = start + newTokens.length;
    return result;
  }

  private async run(plan: Plan, tokens: ArrayLike<number>, start: number, options: RunOptions): Promise<ForwardResult> {
    if (this.busy) throw new Error("A pass was started while another one is running");
    if (options.profile && !this.device.features.has("timestamp-query")) throw new Error("Profiling needs the timestamp-query feature");
    this.busy = true;
    try {
      const began = performance.now();
      const { device } = this;
      const count = tokens.length;
      const vocabBytes = this.weights.config.vocabSize * 4;
      device.queue.writeBuffer(this.tokens, 0, Uint32Array.from(tokens));
      // An everyRow pass takes the one-row form of every step, and ends in the head over every row.
      const everyRow = options.everyRow === true && plan.rowLogits !== undefined;
      const steps = everyRow ? [...plan.steps.filter((step) => step.kind === "compute" && step.name !== "logits"), plan.rowLogits!] : plan.steps;
      const form = (step: ComputeStep) => ((count === 1 || everyRow) && step.oneRow ? step.oneRow : step);
      const key = `${count}:${start}:${everyRow}`;
      // A skipCompute step stands in for a real one, which always has a new position to write.
      if (plan.paramsWrittenFor !== key || options.skipCompute) {
        for (const step of steps) if (step.kind === "compute") device.queue.writeBuffer(step.paramsBuffer, 0, form(step).params(count, start));
        plan.paramsWrittenFor = key;
      }

      const computeSteps = steps.filter((step) => step.kind === "compute");
      const querySet = options.profile ? device.createQuerySet({ type: "timestamp", count: computeSteps.length * 2 }) : null;
      const traced: { name: string; shape: number[]; staging: GPUBuffer }[] = [];
      let encoder = device.createCommandEncoder();
      let query = 0;
      let encoded = 0;
      for (const step of steps) {
        if (step.kind === "copyLastRow") {
          encoder.copyBufferToBuffer(step.source, (count - 1) * step.width * 4, step.target, 0, step.width * 4);
          continue;
        }
        const pass = encoder.beginComputePass({
          label: step.name,
          timestampWrites: querySet ? { querySet, beginningOfPassWriteIndex: query++, endOfPassWriteIndex: query++ } : undefined,
        });
        const use = form(step);
        pass.setPipeline(use.pipeline);
        pass.setBindGroup(0, use.bindGroup);
        if (options.skipCompute) pass.dispatchWorkgroups(0);
        else pass.dispatchWorkgroups(...use.workgroups(count, start));
        pass.end();
        if (options.trace && step.shape) {
          // Scratch buffers are reused by later steps, so each output is copied out right after it is written.
          const shape = step.shape(count, start);
          const size = shape.reduce((a, b) => a * b, 1) * 4;
          const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(step.output, 0, staging, 0, size);
          traced.push({ name: step.name, shape, staging });
        }
        if (options.kernelsPerSubmit && !options.skipCompute && ++encoded % options.kernelsPerSubmit === 0) {
          device.queue.submit([encoder.finish()]);
          await device.queue.onSubmittedWorkDone();
          encoder = device.createCommandEncoder();
        }
      }
      let timestamps: GPUBuffer | null = null;
      if (querySet) {
        const resolved = device.createBuffer({ size: querySet.count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        timestamps = device.createBuffer({ size: querySet.count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        encoder.resolveQuerySet(querySet, 0, querySet.count, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, timestamps, 0, querySet.count * 8);
      }
      let rowLogits: Float32Array[] | undefined;
      let logits: Float32Array;
      if (everyRow) {
        encoder.copyBufferToBuffer(plan.rowLogits!.output, 0, this.rowsReadback, 0, count * vocabBytes);
        device.queue.submit([encoder.finish()]);
      } else {
        const lastRowOffset = this.options.logits === "all" ? (count - 1) * vocabBytes : 0;
        encoder.copyBufferToBuffer(plan.logits, lastRowOffset, this.readback, 0, vocabBytes);
        device.queue.submit([encoder.finish()]);
      }
      const submitted = performance.now();

      if (everyRow) {
        await this.rowsReadback.mapAsync(GPUMapMode.READ, 0, count * vocabBytes);
        const all = new Float32Array(this.rowsReadback.getMappedRange(0, count * vocabBytes).slice(0));
        this.rowsReadback.unmap();
        rowLogits = Array.from({ length: count }, (_, row) => all.subarray(row * this.weights.config.vocabSize, (row + 1) * this.weights.config.vocabSize));
        logits = rowLogits[count - 1];
      } else {
        await this.readback.mapAsync(GPUMapMode.READ);
        logits = new Float32Array(this.readback.getMappedRange().slice(0));
        this.readback.unmap();
      }
      const result: ForwardResult = { logits, rowLogits, cpu: { encodeMs: submitted - began, waitMs: performance.now() - submitted } };

      if (timestamps && querySet) {
        await timestamps.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(timestamps.getMappedRange().slice(0));
        result.profile = computeSteps.map((step, i) => ({ name: step.name, ns: Number(ns[2 * i + 1] - ns[2 * i]) }));
        result.gpuSpanNs = Number(ns[ns.length - 1] - ns[0]);
        timestamps.destroy();
        querySet.destroy();
      }
      if (options.trace) {
        result.trace = new Map<string, TracedTensor>();
        await Promise.all(traced.map(({ staging }) => staging.mapAsync(GPUMapMode.READ)));
        for (const { name, shape, staging } of traced) {
          result.trace.set(name, { shape, data: new Float32Array(staging.getMappedRange().slice(0)) });
          staging.destroy();
        }
      }
      return result;
    } finally {
      this.busy = false;
    }
  }
}
