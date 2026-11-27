import matmulBlockedWgsl from "./kernels/matmul_blocked.wgsl?raw";
import matmulNaiveWgsl from "./kernels/matmul_naive.wgsl?raw";
import matmulTiledWgsl from "./kernels/matmul_tiled.wgsl?raw";
import matvecSplitWgsl from "./kernels/matvec_split.wgsl?raw";

/**
 * One way of computing out = x @ w + bias. Every kernel has the bindings and Params of
 * matmul_naive.wgsl and is correct for any number of rows, so the engine can swap one for
 * another without touching anything else. They differ in how fast they are for many rows
 * (prefill) and for one row (a decode step).
 */
export interface MatmulKernel {
  code: string;
  /**
   * Which copy of a block's weight matrix the kernel reads. "stored" is the checkpoint's own
   * (k, n) layout. "transposed" is an (n, k) copy made on the GPU when the kernel is first
   * selected, in which each output's weights are contiguous. The output head's table is
   * (n, k) as stored, and every kernel reads it in place.
   */
  weights: "stored" | "transposed";
  /** Workgroups to dispatch. nByK says whether the weights it is given are laid out (n, k). */
  workgroups: (rows: number, k: number, n: number, nByK: boolean) => [number, number, number];
}

const groups = (count: number, size: number) => Math.ceil(count / size);

/** Sets "const NAME: u32 = ...u;" declarations in a kernel's source. */
export function specialize(code: string, constants: Record<string, number>): string {
  for (const [name, value] of Object.entries(constants)) {
    const pattern = new RegExp("const " + name + ": u32 = \\d+u;");
    if (!pattern.test(code)) throw new Error("The kernel has no constant " + name);
    code = code.replace(pattern, "const " + name + ": u32 = " + value + "u;");
  }
  return code;
}

/** One invocation per output element, each walking the whole inner dimension. */
export const naiveKernel = (weights: MatmulKernel["weights"]): MatmulKernel => ({
  code: matmulNaiveWgsl,
  weights,
  workgroups: (rows, _k, n) => [groups(n, 8), groups(rows, 8), 1],
});

/** Tiles of x and w copied into workgroup storage: tile x tile invocations, depth values of k at a time. */
export const tiledKernel = (tile: number, depth = tile): MatmulKernel => ({
  code: specialize(matmulTiledWgsl, { TILE: tile, DEPTH: depth }),
  weights: "stored",
  workgroups: (rows, _k, n) => [groups(n, tile), groups(rows, tile), 1],
});

/** A 4 x 4 block of outputs per invocation, with all 16 sums in registers. */
export const blockedKernel = (weights: MatmulKernel["weights"]): MatmulKernel => ({
  code: matmulBlockedWgsl,
  weights,
  workgroups: (rows, _k, n) => [groups(n, 32), groups(rows, 32), 1],
});

/** Each output's inner product split across several invocations. */
export const splitKernel = (weights: MatmulKernel["weights"], split = 64, items = 4): MatmulKernel => ({
  code: specialize(matvecSplitWgsl, { SPLIT: split, ITEMS: items }),
  weights,
  workgroups: (rows, _k, n, nByK) => [groups(nByK ? n : n / 4, items), rows, 1],
});

/** The kernels the engine's options can name. */
export const MATMUL_KERNELS = {
  naive: naiveKernel("stored"),
  // 32 x 32 invocations and all 32,768 bytes of workgroup storage, both above the WebGPU
  // defaults; the device asks for those limits.
  tiled: tiledKernel(32, 128),
  blocked: blockedKernel("stored"),
  split: splitKernel("stored"),
  "split-transposed": splitKernel("transposed"),
} satisfies Record<string, MatmulKernel>;

export type MatmulName = keyof typeof MATMUL_KERNELS;

export const MATMUL_LABELS: Record<MatmulName, string> = {
  naive: "naive: one invocation per output",
  tiled: "tiled: workgroup storage",
  blocked: "blocked: 4 x 4 outputs per invocation",
  split: "split: many invocations per output",
  "split-transposed": "split, transposed weights (+340 MB)",
};
