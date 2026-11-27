import { parseSafetensors, tensorF32, type SafetensorsFile } from "../safetensors.ts";

export interface ReferenceTensor {
  name: string;
  shape: number[];
  max_abs: number;
  /** Largest gap between fp32 and fp64 PyTorch at this tensor: the scale of pure rounding error. */
  fp64_max_abs_err: number;
  fp64_mean_abs_err: number;
}

export interface ReferencePrompt {
  name: string;
  text: string;
  token_ids: number[];
  file: string;
  tensors: ReferenceTensor[];
  argmax_per_position: number[];
  top5_ids: number[];
  top5_logits: number[];
  top5_tokens: string[];
}

export interface Manifest {
  model: string;
  torch: string;
  transformers: string;
  device: string;
  dtype: string;
  checks: Record<string, boolean | number>;
  /** Present in the dumps made with quantized weights (reference/<precision>/). */
  precision?: string;
  /** SHA-256 of each quantized weight tensor as stored, followed by its scales. */
  quantized_sha256?: Record<string, string>;
  prompts: ReferencePrompt[];
  greedy: {
    prompt: string;
    new_token_ids: number[];
    top1_minus_top2: number[];
    fp64_new_token_ids: number[];
    text: string;
  };
}

export const REFERENCE_URL = "/reference";

async function get(path: string): Promise<Response> {
  const res = await fetch(`${REFERENCE_URL}/${path}`);
  if (!res.ok) throw new Error(`${REFERENCE_URL}/${path}: HTTP ${res.status}. Run pnpm reference.`);
  return res;
}

/** Where a precision's dump is: fp32 at the top, the quantized ones in a folder each. */
const folder = (precision: string) => (precision === "fp32" ? "" : precision + "/");

export async function loadManifest(precision = "fp32"): Promise<Manifest> {
  return (await get(folder(precision) + "manifest.json")).json();
}

export async function loadReferenceTensors(prompt: ReferencePrompt, precision = "fp32"): Promise<SafetensorsFile> {
  return parseSafetensors(await (await get(folder(precision) + prompt.file)).arrayBuffer());
}

export { tensorF32 };
