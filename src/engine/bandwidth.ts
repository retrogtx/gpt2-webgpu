import type { Engine } from "./engine.ts";

/**
 * The fastest this project's reference machine (Apple M4 Pro, 16-core GPU) was measured to
 * read memory from a compute shader: pnpm bench --mode roofline, stage 3.
 */
export const MEASURED_PEAK_GB_PER_SEC = 252;
/** Apple's published memory bandwidth for the M4 Pro. Quoted, not verified here. */
export const QUOTED_PEAK_GB_PER_SEC = 273;

/** Whether a step of a pass, by its name, is a matmul that reads a weight matrix. */
export const isMatmul = (step: string) => step === "logits" || step.endsWith(".attn.c_attn") || step.endsWith(".attn") || step.endsWith(".mlp.c_fc") || step.endsWith(".mlp");

/** Bytes of the 49 matrices the matmuls of one pass read, each counted once, at the engine's precision. */
export function matmulWeightBytes(engine: Engine): number {
  const { weights } = engine;
  return [weights.wte, ...weights.blocks.flatMap((b) => [b.attnWeight, b.attnProjWeight, b.fcWeight, b.mlpProjWeight])].reduce((total, matrix) => total + engine.storedBytes(matrix), 0);
}

/**
 * Bytes of weights one decode step reads at the engine's precision: every block parameter,
 * the whole token table (the output head multiplies by all of it), the final layernorm, and
 * one row of position embeddings.
 */
export function weightBytesPerToken(engine: Engine): number {
  const { weights } = engine;
  const blocks = weights.blocks.reduce((total, block) => total + Object.values(block).reduce((sum, buffer: GPUBuffer) => sum + engine.storedBytes(buffer), 0), 0);
  return blocks + engine.storedBytes(weights.wte) + weights.lnFWeight.size + weights.lnFBias.size + weights.config.nEmbd * 4;
}
