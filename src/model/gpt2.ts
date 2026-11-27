import { parseSafetensors, type SafetensorsFile } from "../safetensors.ts";

export interface Gpt2Config {
  nLayer: number;
  nHead: number;
  nEmbd: number;
  nPositions: number;
  vocabSize: number;
  layerNormEps: number;
}

export interface BlockWeights {
  ln1Weight: GPUBuffer;
  ln1Bias: GPUBuffer;
  attnWeight: GPUBuffer;
  attnBias: GPUBuffer;
  attnProjWeight: GPUBuffer;
  attnProjBias: GPUBuffer;
  ln2Weight: GPUBuffer;
  ln2Bias: GPUBuffer;
  fcWeight: GPUBuffer;
  fcBias: GPUBuffer;
  mlpProjWeight: GPUBuffer;
  mlpProjBias: GPUBuffer;
}

export interface Gpt2Weights {
  config: Gpt2Config;
  wte: GPUBuffer;
  wpe: GPUBuffer;
  blocks: BlockWeights[];
  lnFWeight: GPUBuffer;
  lnFBias: GPUBuffer;
  bytes: number;
}

export const LOCAL_MODEL_URL = "/weights/gpt2";

export async function fetchConfig(baseUrl: string): Promise<Gpt2Config> {
  const res = await fetch(`${baseUrl}/config.json`);
  if (!res.ok) throw new Error(`${baseUrl}/config.json: HTTP ${res.status}. Run pnpm fetch-weights.`);
  const c = await res.json();
  if (c.activation_function !== "gelu_new") throw new Error(`Unsupported activation ${c.activation_function}; the engine implements gelu_new.`);
  return { nLayer: c.n_layer, nHead: c.n_head, nEmbd: c.n_embd, nPositions: c.n_positions, vocabSize: c.vocab_size, layerNormEps: c.layer_norm_epsilon };
}

export async function fetchWeights(baseUrl: string, onProgress?: (received: number, total: number) => void): Promise<SafetensorsFile> {
  const res = await fetch(`${baseUrl}/model.safetensors`);
  if (!res.ok || !res.body) throw new Error(`${baseUrl}/model.safetensors: HTTP ${res.status}. Run pnpm fetch-weights.`);
  const total = Number(res.headers.get("content-length"));
  if (!total) return parseSafetensors(await res.arrayBuffer());
  const bytes = new Uint8Array(total);
  let received = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, received);
    received += value.byteLength;
    onProgress?.(received, total);
  }
  if (received !== total) throw new Error(`model.safetensors: received ${received} of ${total} bytes`);
  return parseSafetensors(bytes.buffer);
}

/**
 * Copies every parameter to the GPU as fp32, exactly as stored. Conv1D weights stay
 * (in, out). The per-block `attn.bias` tensors in the file are 1024x1024 causal-mask
 * buffers, not parameters, and are skipped: the attention kernel masks by index.
 */
export function uploadWeights(device: GPUDevice, file: SafetensorsFile, config: Gpt2Config): Gpt2Weights {
  const { nEmbd: c, nLayer, vocabSize, nPositions } = config;
  let bytes = 0;
  const upload = (name: string, shape: number[]): GPUBuffer => {
    const t = file.tensors.get(name);
    if (!t) throw new Error(`Checkpoint has no tensor ${name}`);
    if (t.dtype !== "F32" || t.shape.length !== shape.length || t.shape.some((d, i) => d !== shape[i])) {
      throw new Error(`${name}: expected F32 ${JSON.stringify(shape)}, found ${t.dtype} ${JSON.stringify(t.shape)}`);
    }
    if (t.byteLength > device.limits.maxStorageBufferBindingSize) {
      throw new Error(`${name} needs ${t.byteLength} bytes but this device binds at most ${device.limits.maxStorageBufferBindingSize}`);
    }
    const buffer = device.createBuffer({ label: name, size: t.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, file.buffer, t.byteOffset, t.byteLength);
    bytes += t.byteLength;
    return buffer;
  };
  const blocks: BlockWeights[] = [];
  for (let i = 0; i < nLayer; i++) {
    blocks.push({
      ln1Weight: upload(`h.${i}.ln_1.weight`, [c]),
      ln1Bias: upload(`h.${i}.ln_1.bias`, [c]),
      attnWeight: upload(`h.${i}.attn.c_attn.weight`, [c, 3 * c]),
      attnBias: upload(`h.${i}.attn.c_attn.bias`, [3 * c]),
      attnProjWeight: upload(`h.${i}.attn.c_proj.weight`, [c, c]),
      attnProjBias: upload(`h.${i}.attn.c_proj.bias`, [c]),
      ln2Weight: upload(`h.${i}.ln_2.weight`, [c]),
      ln2Bias: upload(`h.${i}.ln_2.bias`, [c]),
      fcWeight: upload(`h.${i}.mlp.c_fc.weight`, [c, 4 * c]),
      fcBias: upload(`h.${i}.mlp.c_fc.bias`, [4 * c]),
      mlpProjWeight: upload(`h.${i}.mlp.c_proj.weight`, [4 * c, c]),
      mlpProjBias: upload(`h.${i}.mlp.c_proj.bias`, [c]),
    });
  }
  return {
    config,
    wte: upload("wte.weight", [vocabSize, c]),
    wpe: upload("wpe.weight", [nPositions, c]),
    blocks,
    lnFWeight: upload("ln_f.weight", [c]),
    lnFBias: upload("ln_f.bias", [c]),
    bytes,
  };
}

export async function loadModel(device: GPUDevice, baseUrl = LOCAL_MODEL_URL, onProgress?: (received: number, total: number) => void): Promise<Gpt2Weights> {
  const config = await fetchConfig(baseUrl);
  return uploadWeights(device, await fetchWeights(baseUrl, onProgress), config);
}
