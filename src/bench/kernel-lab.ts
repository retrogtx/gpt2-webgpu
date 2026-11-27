// Kernel-level measurements: each matmul kernel alone, at GPT-2's real matrix shapes, on
// random data, and a kernel that only reads memory. No model weights are involved.
import { blockedKernel, MATMUL_KERNELS, naiveKernel, specialize, splitKernel, tiledKernel, type MatmulKernel } from "../engine/matmul.ts";
import type { GpuReport } from "../gpu/device.ts";
import blocked4x8Wgsl from "./matmul_blocked4x8.wgsl?raw";
import blocked8Wgsl from "./matmul_blocked8.wgsl?raw";
import columns4Wgsl from "./matmul_columns4.wgsl?raw";
import scalarSplitWgsl from "./matvec_split_scalar.wgsl?raw";
import streamSumWgsl from "./stream_sum.wgsl?raw";

const scalarSplit = (weights: MatmulKernel["weights"], split: number, outputs: number): MatmulKernel => ({
  code: specialize(scalarSplitWgsl, { SPLIT: split, OUTPUTS: outputs }),
  weights,
  workgroups: (rows, _k, n) => [Math.ceil(n / outputs), rows, 1],
});

/** The engine's kernels plus variants that exist only to isolate one mechanism at a time. */
export const LAB_KERNELS: Record<string, MatmulKernel> = {
  naive: MATMUL_KERNELS.naive,
  "naive-t": naiveKernel("transposed"),
  "tiled-8": tiledKernel(8),
  "tiled-16": tiledKernel(16),
  "tiled-32": tiledKernel(32),
  "tiled-16x64": tiledKernel(16, 64),
  tiled: MATMUL_KERNELS.tiled,
  columns4: { code: columns4Wgsl, weights: "stored", workgroups: (rows, _k, n) => [Math.ceil(n / 32), Math.ceil(rows / 8), 1] },
  blocked: MATMUL_KERNELS.blocked,
  "blocked-t": blockedKernel("transposed"),
  "blocked-8x4": { code: blocked8Wgsl, weights: "stored", workgroups: (rows, _k, n) => [Math.ceil(n / 32), Math.ceil(rows / 64), 1] },
  "blocked-4x8": { code: blocked4x8Wgsl, weights: "stored", workgroups: (rows, _k, n) => [Math.ceil(n / 64), Math.ceil(rows / 32), 1] },
  "scalar-1x64": scalarSplit("stored", 1, 64),
  "scalar-1x64-t": scalarSplit("transposed", 1, 64),
  "scalar-64x4": scalarSplit("stored", 64, 4),
  "scalar-64x4-t": scalarSplit("transposed", 64, 4),
  "split-1x64-t": splitKernel("transposed", 1, 64),
  "split-16x4": splitKernel("stored", 16, 4),
  "split-16x4-t": splitKernel("transposed", 16, 4),
  "split-64x1": splitKernel("stored", 64, 1),
  "split-64x1-t": splitKernel("transposed", 64, 1),
  split: MATMUL_KERNELS.split,
  "split-transposed": MATMUL_KERNELS["split-transposed"],
};

/** Variants written only for weights stored (k, n); they are skipped for the output head, whose table is (n, k). */
const STORED_ONLY = new Set(["columns4", "blocked-8x4", "blocked-4x8"]);

export const LAB_SHAPES = [
  { name: "768 -> 2304", k: 768, n: 2304, head: false },
  { name: "768 -> 768", k: 768, n: 768, head: false },
  { name: "768 -> 3072", k: 768, n: 3072, head: false },
  { name: "3072 -> 768", k: 3072, n: 768, head: false },
  { name: "768 -> 50257 (head)", k: 768, n: 50257, head: true },
];

export interface KernelCase {
  kernel: string;
  shape: string;
  k: number;
  n: number;
  rows: number;
  /** GPU milliseconds of each timed dispatch, from timestamp queries. Empty without that feature. */
  gpuMs: number[];
  /** Wall-clock milliseconds per dispatch: all timed dispatches in one submit, until onSubmittedWorkDone. */
  wallMs: number;
  /**
   * One-row cases only: GPU milliseconds per dispatch when successive dispatches read
   * different copies of the weights, 256 MB of them in all, so no dispatch finds its weights
   * still in a cache. A decode step reads every matrix once per token, which is this situation.
   */
  coldGpuMs: number[];
  /** Largest absolute difference from an fp64 result, over a sample of outputs whose values are of order 1. */
  maxError: number;
}

export interface KernelBench {
  mode: "kernels";
  gpu: GpuReport;
  cases: KernelCase[];
}

export interface RooflineBench {
  mode: "roofline";
  gpu: GpuReport;
  /** run: vec4s read by each invocation; group: invocations per workgroup. */
  points: { bytes: number; run: number; group: number; invocations: number; gpuMs: number[]; wallMs: number; correct: boolean }[];
}

function seeded(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomArray(length: number, scale: number, random: () => number): Float32Array<ArrayBuffer> {
  const data = new Float32Array(length);
  for (let i = 0; i < length; i++) data[i] = (random() * 2 - 1) * scale;
  return data;
}

/**
 * Runs the same dispatch reps times, one compute pass each, and times every pass on the GPU.
 * Given several bind groups, the passes take them in turn.
 */
async function timeDispatches(device: GPUDevice, pipeline: GPUComputePipeline, bindGroups: GPUBindGroup | GPUBindGroup[], workgroups: [number, number, number], reps: number) {
  const bindGroupList = Array.isArray(bindGroups) ? bindGroups : [bindGroups];
  const timed = device.features.has("timestamp-query");
  const querySet = timed ? device.createQuerySet({ type: "timestamp", count: reps * 2 }) : null;
  const encoder = device.createCommandEncoder();
  for (let i = 0; i < reps; i++) {
    const pass = encoder.beginComputePass({ timestampWrites: querySet ? { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } : undefined });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroupList[i % bindGroupList.length]);
    pass.dispatchWorkgroups(...workgroups);
    pass.end();
  }
  let stamps: GPUBuffer | null = null;
  if (querySet) {
    const resolved = device.createBuffer({ size: reps * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    stamps = device.createBuffer({ size: reps * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    encoder.resolveQuerySet(querySet, 0, reps * 2, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, stamps, 0, reps * 16);
  }
  const start = performance.now();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const wallMs = (performance.now() - start) / reps;
  const gpuMs: number[] = [];
  if (stamps && querySet) {
    await stamps.mapAsync(GPUMapMode.READ);
    const ns = new BigUint64Array(stamps.getMappedRange());
    for (let i = 0; i < reps; i++) gpuMs.push(Number(ns[2 * i + 1] - ns[2 * i]) / 1e6);
    stamps.unmap();
    stamps.destroy();
    querySet.destroy();
  }
  return { gpuMs, wallMs };
}

async function readFloats(device: GPUDevice, buffer: GPUBuffer, bytes: number): Promise<Float32Array> {
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const data = new Float32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return data;
}

export async function kernelBench(device: GPUDevice, gpu: GpuReport, query: URLSearchParams, say: (text: string) => void): Promise<KernelBench> {
  const kernelNames = (query.get("kernels") ?? Object.keys(LAB_KERNELS).join(",")).split(",");
  const rowCounts = (query.get("rows") ?? "1,16,128,1024").split(",").map(Number);
  const shapes = LAB_SHAPES.filter((shape) => !query.has("shapes") || query.get("shapes")!.split(",").includes(String(shape.n) + "x" + String(shape.k)) || query.get("shapes") === "all");
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const pipelines = new Map<string, GPUComputePipeline>();
  const cases: KernelCase[] = [];

  for (const shape of shapes) {
    const { k, n } = shape;
    const random = seeded(k * 31 + n);
    say("Kernels: preparing " + shape.name);
    // The (n, k) layout is generated first; the stored (k, n) layout is its transpose.
    const wRows = randomArray(n * k, 1 / Math.sqrt(k), random);
    const biasData = randomArray(n, 1, random);
    const upload = (data: Float32Array<ArrayBuffer>) => {
      const buffer = device.createBuffer({ size: data.byteLength, usage: storage });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const wTransposed = upload(wRows);
    let wStored: GPUBuffer | null = null;
    if (!shape.head) {
      const data = new Float32Array(k * n);
      for (let j = 0; j < n; j++) for (let i = 0; i < k; i++) data[i * n + j] = wRows[j * k + i];
      wStored = upload(data);
    }
    const bias = upload(biasData);
    // Extra copies of the weights for the cold one-row measurement, 256 MB per layout.
    const copyCount = shape.head || !rowCounts.includes(1) ? 0 : Math.ceil((256 * 1024 * 1024) / (k * n * 4));
    const copies = (source: GPUBuffer | null) => {
      if (!source || copyCount === 0) return [];
      const encoder = device.createCommandEncoder();
      const list = Array.from({ length: copyCount }, () => {
        const buffer = device.createBuffer({ size: source.size, usage: storage });
        encoder.copyBufferToBuffer(source, 0, buffer, 0, source.size);
        return buffer;
      });
      device.queue.submit([encoder.finish()]);
      return list;
    };
    const transposedCopies = copies(wTransposed);
    const storedCopies = copies(wStored);

    for (const rows of shape.head ? rowCounts.filter((r) => r === 1) : rowCounts) {
      const xData = randomArray(rows * k, 1, random);
      const x = upload(xData);
      const out = device.createBuffer({ size: rows * n * 4, usage: storage });
      const samples = Array.from({ length: 48 }, () => ({ row: Math.floor(random() * rows), col: Math.floor(random() * n) }));
      samples.push({ row: rows - 1, col: n - 1 }, { row: 0, col: 0 });
      const expected = samples.map(({ row, col }) => {
        let sum = 0;
        for (let i = 0; i < k; i++) sum += xData[row * k + i] * wRows[col * k + i];
        return sum + biasData[col];
      });

      for (const name of kernelNames) {
        if (shape.head && STORED_ONLY.has(name)) continue;
        const kernel = LAB_KERNELS[name];
        if (!kernel) throw new Error("Unknown kernel " + name);
        say("Kernels: " + shape.name + ", " + rows + " row(s), " + name);
        let pipeline = pipelines.get(name);
        if (!pipeline) {
          pipeline = await device.createComputePipelineAsync({ label: name, layout: "auto", compute: { module: device.createShaderModule({ label: name, code: kernel.code }), entryPoint: "main" } });
          pipelines.set(name, pipeline);
        }
        const useTransposed = shape.head || kernel.weights === "transposed";
        const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(params, 0, new Uint32Array([rows, k, n, useTransposed ? 1 : 0]));
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [params, x, useTransposed ? wTransposed : wStored!, bias, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const workgroups = kernel.workgroups(rows, k, n, useTransposed);
        const macs = rows * k * n;
        await timeDispatches(device, pipeline, bindGroup, workgroups, 3);
        const { gpuMs, wallMs } = await timeDispatches(device, pipeline, bindGroup, workgroups, macs > 5e8 ? 5 : macs > 5e7 ? 12 : 30);
        let coldGpuMs: number[] = [];
        if (rows === 1 && copyCount > 0) {
          const bindGroups = (useTransposed ? transposedCopies : storedCopies).map((weight) =>
            device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [params, x, weight, bias, out].map((buffer, binding) => ({ binding, resource: { buffer } })) }),
          );
          // Two rounds over all the copies; the second is the measurement.
          coldGpuMs = (await timeDispatches(device, pipeline, bindGroups, workgroups, copyCount * 2)).gpuMs.slice(copyCount);
        }
        const got = await readFloats(device, out, rows * n * 4);
        const maxError = Math.max(...samples.map(({ row, col }, i) => Math.abs(got[row * n + col] - expected[i])));
        cases.push({ kernel: name, shape: shape.name, k, n, rows, gpuMs, wallMs, coldGpuMs, maxError });
        params.destroy();
        // The next kernel must not pass by reading this one's output.
        device.queue.writeBuffer(out, 0, new Float32Array(rows * n));
      }
      x.destroy();
      out.destroy();
    }
    for (const buffer of [...transposedCopies, ...storedCopies]) buffer.destroy();
    wTransposed.destroy();
    wStored?.destroy();
    bias.destroy();
  }
  return { mode: "kernels", gpu, cases };
}

export async function rooflineBench(device: GPUDevice, gpu: GpuReport, query: URLSearchParams, say: (text: string) => void): Promise<RooflineBench> {
  const sizes = (query.get("mb") ?? "64,256,1024").split(",").map((mb) => Number(mb) * 1024 * 1024).filter((bytes) => bytes <= device.limits.maxStorageBufferBindingSize);
  const runLengths = (query.get("lengths") ?? "2,4,8,16,64,256,1024,4096,16384,65536").split(",").map(Number);
  const points: RooflineBench["points"] = [];
  for (const group of [64, 256]) {
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: specialize(streamSumWgsl, { GROUP: group }) }), entryPoint: "main" } });
    for (const bytes of sizes) {
      say("Read bandwidth: filling " + bytes / 1048576 + " MB");
      const data = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const ones = new Float32Array(16 * 1024 * 1024).fill(1);
      for (let offset = 0; offset < bytes; offset += ones.byteLength) device.queue.writeBuffer(data, offset, ones, 0, Math.min(ones.length, (bytes - offset) / 4));
      const vectors = bytes / 16;
      for (const run of runLengths) {
        const invocations = vectors / run;
        if (invocations < group) continue;
        // Two dimensions, so that short runs of a large buffer fit the per-dimension limit.
        const groupsX = Math.min(Math.ceil(invocations / group), 16384);
        const groupsY = Math.ceil(invocations / (groupsX * group));
        say("Read bandwidth: " + bytes / 1048576 + " MB in runs of " + run * 16 + " bytes, workgroups of " + group);
        const out = device.createBuffer({ size: invocations * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(params, 0, new Uint32Array([run, invocations, groupsX * group]));
        const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [params, data, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        await timeDispatches(device, pipeline, bindGroup, [groupsX, groupsY, 1], 3);
        const { gpuMs, wallMs } = await timeDispatches(device, pipeline, bindGroup, [groupsX, groupsY, 1], 12);
        const got = await readFloats(device, out, invocations * 4);
        points.push({ bytes, run, group, invocations, gpuMs, wallMs, correct: got[0] === run * 4 && got[invocations - 1] === run * 4 });
        out.destroy();
        params.destroy();
      }
      data.destroy();
    }
  }
  return { mode: "roofline", gpu, points };
}
