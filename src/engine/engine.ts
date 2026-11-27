import type { Gpt2Weights } from "../model/gpt2.ts";
import addWgsl from "./kernels/add.wgsl?raw";
import attentionMixWgsl from "./kernels/attention_mix.wgsl?raw";
import attentionScoresWgsl from "./kernels/attention_scores.wgsl?raw";
import embeddingWgsl from "./kernels/embedding.wgsl?raw";
import geluWgsl from "./kernels/gelu.wgsl?raw";
import layernormWgsl from "./kernels/layernorm.wgsl?raw";
import matmulNaiveWgsl from "./kernels/matmul_naive.wgsl?raw";
import softmaxWgsl from "./kernels/softmax.wgsl?raw";

/** Matmul kernels selectable at runtime. Every variant shares the bindings and Params of matmul_naive.wgsl. */
export const MATMUL_KERNELS = {
  naive: matmulNaiveWgsl,
} as const;

/**
 * Runtime switches. The defaults are the naive baseline, and every optimization a later
 * stage adds is another value here, so before and after are measurable in one build.
 */
export interface EngineOptions {
  matmul: keyof typeof MATMUL_KERNELS;
  /**
   * "all" computes logits for every position, as a plain forward pass does. "last" computes
   * them only for the final position, the only row generation reads.
   */
  logits: "all" | "last";
}

export const BASELINE_OPTIONS: EngineOptions = { matmul: "naive", logits: "all" };

export interface TracedTensor {
  shape: number[];
  data: Float32Array;
}

export interface ForwardResult {
  /** Logits for the last position, one per vocabulary entry. */
  logits: Float32Array;
  /** Every intermediate tensor by name, when tracing was requested. */
  trace?: Map<string, TracedTensor>;
}

// Workgroup sizes, matching @workgroup_size in the kernels.
const GRID = 8; // 2D kernels: one invocation per output element
const ROWS = 64; // one invocation per row
const FLAT = 256; // elementwise kernels

interface ComputeStep {
  kind: "compute";
  name: string;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  paramsBuffer: GPUBuffer;
  params: (t: number) => Uint32Array<ArrayBuffer>;
  workgroups: (t: number) => [number, number, number];
  output: GPUBuffer;
  shape: (t: number) => number[];
}

/** Copies the last row of one buffer to the start of another. */
interface CopyLastRowStep {
  kind: "copyLastRow";
  source: GPUBuffer;
  target: GPUBuffer;
  width: number;
}

type Step = ComputeStep | CopyLastRowStep;

const f32Bits = (value: number) => new Uint32Array(new Float32Array([value]).buffer)[0];
const groups = (count: number, size: number) => Math.ceil(count / size);

export class Engine {
  readonly device: GPUDevice;
  readonly weights: Gpt2Weights;
  readonly maxTokens: number;
  private optionsValue: EngineOptions;
  private pipelines = new Map<string, GPUComputePipeline>();
  private scratch = new Map<string, GPUBuffer>();
  private steps: Step[] = [];
  private logitsBuffer!: GPUBuffer;
  private tokens: GPUBuffer;
  private readback: GPUBuffer;
  private zeroBias: GPUBuffer;
  private paramsWrittenFor = -1;
  private busy = false;

  private constructor(device: GPUDevice, weights: Gpt2Weights, options: EngineOptions, maxTokens: number) {
    this.device = device;
    this.weights = weights;
    this.optionsValue = options;
    this.maxTokens = maxTokens;
    const { vocabSize } = weights.config;
    this.tokens = device.createBuffer({ label: "tokens", size: maxTokens * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.readback = device.createBuffer({ label: "logits readback", size: vocabSize * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // The output head has no bias, so it runs through the same matmul kernel with a bias of zeros.
    this.zeroBias = device.createBuffer({ label: "zero bias", size: vocabSize * 4, usage: GPUBufferUsage.STORAGE });
  }

  /**
   * Scratch buffers are allocated once for `maxTokens` positions and reused by every block
   * and every forward pass; only the sequence length in each kernel's params changes.
   */
  static async create(device: GPUDevice, weights: Gpt2Weights, options: EngineOptions = BASELINE_OPTIONS, maxTokens = weights.config.nPositions): Promise<Engine> {
    if (maxTokens > weights.config.nPositions) throw new Error(`maxTokens ${maxTokens} exceeds the model's ${weights.config.nPositions} positions`);
    const engine = new Engine(device, weights, options, maxTokens);
    await engine.build();
    return engine;
  }

  get options(): EngineOptions {
    return this.optionsValue;
  }

  /** Switches kernels or strategy. Takes effect on the next forward pass. */
  async setOptions(options: EngineOptions): Promise<void> {
    if (this.busy) throw new Error("setOptions called during a forward pass");
    this.optionsValue = options;
    await this.build();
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
    const { device, weights } = this;
    const { nEmbd: c, nHead, nLayer, vocabSize, layerNormEps } = weights.config;
    const headDim = c / nHead;
    const max = this.maxTokens;

    const embedding = await this.pipeline("embedding", embeddingWgsl);
    const layernorm = await this.pipeline("layernorm", layernormWgsl);
    const matmul = await this.pipeline(`matmul:${this.options.matmul}`, MATMUL_KERNELS[this.options.matmul]);
    const gelu = await this.pipeline("gelu", geluWgsl);
    const add = await this.pipeline("add", addWgsl);
    const scores = await this.pipeline("attention_scores", attentionScoresWgsl);
    const softmax = await this.pipeline("softmax", softmaxWgsl);
    const mix = await this.pipeline("attention_mix", attentionMixWgsl);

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
      params: (t: number) => number[],
      workgroups: ComputeStep["workgroups"],
      shape: ComputeStep["shape"],
    ) => {
      const paramsBuffer = device.createBuffer({ label: `${name} params`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bindGroup = device.createBindGroup({
        label: name,
        layout: pipeline.getBindGroupLayout(0),
        entries: [paramsBuffer, ...inputs, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const packed = (t: number) => {
        const words = new Uint32Array(4);
        words.set(params(t));
        return words;
      };
      steps.push({ kind: "compute", name, pipeline, bindGroup, paramsBuffer, params: packed, workgroups, output, shape });
    };
    const linear = (name: string, input: GPUBuffer, weight: GPUBuffer, bias: GPUBuffer, output: GPUBuffer, k: number, n: number) =>
      compute(name, matmul, [input, weight, bias], output, (t) => [t, k, n, 0], (t) => [groups(n, GRID), groups(t, GRID), 1], (t) => [t, n]);
    const norm = (name: string, input: GPUBuffer, weight: GPUBuffer, bias: GPUBuffer, output: GPUBuffer) =>
      compute(name, layernorm, [input, weight, bias], output, (t) => [t, c, f32Bits(layerNormEps)], (t) => [groups(t, ROWS), 1, 1], (t) => [t, c]);
    const residual = (name: string, a: GPUBuffer, b: GPUBuffer, output: GPUBuffer) =>
      compute(name, add, [a, b], output, (t) => [t * c], (t) => [groups(t * c, FLAT), 1, 1], (t) => [t, c]);

    compute("emb", embedding, [this.tokens, weights.wte, weights.wpe], x, (t) => [t, c], (t) => [groups(c, GRID), groups(t, GRID), 1], (t) => [t, c]);

    for (let i = 0; i < nLayer; i++) {
      const b = weights.blocks[i];
      const p = `h.${i}`;
      norm(`${p}.ln_1`, x, b.ln1Weight, b.ln1Bias, normed);
      linear(`${p}.attn.c_attn`, normed, b.attnWeight, b.attnBias, qkv, c, 3 * c);
      compute(`${p}.attn.scores`, scores, [qkv], attnScores, (t) => [t, nHead, headDim], (t) => [groups(t, GRID), groups(t, GRID), nHead], (t) => [nHead, t, t]);
      compute(`${p}.attn.probs`, softmax, [attnScores], attnProbs, (t) => [nHead * t, t], (t) => [groups(nHead * t, ROWS), 1, 1], (t) => [nHead, t, t]);
      compute(`${p}.attn.mix`, mix, [attnProbs, qkv], mixed, (t) => [t, nHead, headDim], (t) => [groups(c, GRID), groups(t, GRID), 1], (t) => [t, c]);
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
    if (this.options.logits === "all") {
      this.logitsBuffer = this.buffer("logits_all", vocabSize);
      compute("logits", matmul, [normed, weights.wte, this.zeroBias], this.logitsBuffer, (t) => [t, c, vocabSize, 1], (t) => [groups(vocabSize, GRID), groups(t, GRID), 1], (t) => [t, vocabSize]);
    } else {
      const lastRow = this.buffer("last_row", c, 1);
      this.logitsBuffer = this.buffer("logits_last", vocabSize, 1);
      steps.push({ kind: "copyLastRow", source: normed, target: lastRow, width: c });
      compute("logits", matmul, [lastRow, weights.wte, this.zeroBias], this.logitsBuffer, () => [1, c, vocabSize, 1], () => [groups(vocabSize, GRID), 1, 1], () => [1, vocabSize]);
    }

    this.steps = steps;
    this.paramsWrittenFor = -1;
  }

  /**
   * Runs the whole model over `tokens` and resolves once the last position's logits have
   * been read back, which is the point at which the GPU work is known to be finished.
   */
  async forward(tokens: ArrayLike<number>, options: { trace?: boolean } = {}): Promise<ForwardResult> {
    const t = tokens.length;
    if (t < 1 || t > this.maxTokens) throw new Error(`Sequence length ${t} is outside 1..${this.maxTokens}`);
    if (this.busy) throw new Error("forward called while another forward pass is running");
    this.busy = true;
    try {
      const { device } = this;
      const vocabBytes = this.weights.config.vocabSize * 4;
      device.queue.writeBuffer(this.tokens, 0, Uint32Array.from(tokens));
      if (t !== this.paramsWrittenFor) {
        for (const step of this.steps) if (step.kind === "compute") device.queue.writeBuffer(step.paramsBuffer, 0, step.params(t));
        this.paramsWrittenFor = t;
      }

      const traced: { name: string; shape: number[]; staging: GPUBuffer }[] = [];
      const encoder = device.createCommandEncoder();
      for (const step of this.steps) {
        if (step.kind === "copyLastRow") {
          encoder.copyBufferToBuffer(step.source, (t - 1) * step.width * 4, step.target, 0, step.width * 4);
          continue;
        }
        const pass = encoder.beginComputePass({ label: step.name });
        pass.setPipeline(step.pipeline);
        pass.setBindGroup(0, step.bindGroup);
        pass.dispatchWorkgroups(...step.workgroups(t));
        pass.end();
        if (options.trace) {
          // Scratch buffers are reused by later steps, so each output is copied out right after it is written.
          const shape = step.shape(t);
          const size = shape.reduce((a, b) => a * b, 1) * 4;
          const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(step.output, 0, staging, 0, size);
          traced.push({ name: step.name, shape, staging });
        }
      }
      const lastRowOffset = this.options.logits === "all" ? (t - 1) * vocabBytes : 0;
      encoder.copyBufferToBuffer(this.logitsBuffer, lastRowOffset, this.readback, 0, vocabBytes);
      device.queue.submit([encoder.finish()]);

      await this.readback.mapAsync(GPUMapMode.READ);
      const logits = new Float32Array(this.readback.getMappedRange().slice(0));
      this.readback.unmap();
      if (!options.trace) return { logits };

      const trace = new Map<string, TracedTensor>();
      await Promise.all(traced.map(({ staging }) => staging.mapAsync(GPUMapMode.READ)));
      for (const { name, shape, staging } of traced) {
        trace.set(name, { shape, data: new Float32Array(staging.getMappedRange().slice(0)) });
        staging.destroy();
      }
      return { logits, trace };
    } finally {
      this.busy = false;
    }
  }
}
