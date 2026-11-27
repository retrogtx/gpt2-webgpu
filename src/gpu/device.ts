export class WebGpuUnavailable extends Error {}

/** The limits later stages size their kernels and buffers against. */
export const REPORTED_LIMITS = [
  "maxBufferSize",
  "maxStorageBufferBindingSize",
  "maxUniformBufferBindingSize",
  "maxStorageBuffersPerShaderStage",
  "maxBindGroups",
  "maxComputeWorkgroupStorageSize",
  "maxComputeInvocationsPerWorkgroup",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupsPerDimension",
  "minStorageBufferOffsetAlignment",
] as const satisfies readonly (keyof GPUSupportedLimits)[];

export interface GpuReport {
  userAgent: string;
  adapter: { vendor: string; architecture: string; device: string; description: string; isFallbackAdapter: boolean };
  shaderF16: boolean;
  timestampQuery: boolean;
  features: string[];
  /** What the adapter supports. */
  adapterLimits: Record<(typeof REPORTED_LIMITS)[number], number>;
  /** What the device was actually created with. */
  deviceLimits: Record<(typeof REPORTED_LIMITS)[number], number>;
}

export interface Gpu {
  adapter: GPUAdapter;
  device: GPUDevice;
  report: GpuReport;
}

function pickLimits(limits: GPUSupportedLimits) {
  return Object.fromEntries(REPORTED_LIMITS.map((name) => [name, limits[name]])) as GpuReport["adapterLimits"];
}

export async function requestGpu(): Promise<Gpu> {
  if (!("gpu" in navigator)) {
    throw new WebGpuUnavailable(
      "This browser does not expose WebGPU (navigator.gpu is missing). Use a recent Chrome, Edge, or Safari on a secure origin (https or localhost).",
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new WebGpuUnavailable(
      "WebGPU is present but no GPU adapter was returned. Check that hardware acceleration is on in the browser settings and that chrome://gpu lists WebGPU as enabled.",
    );
  }
  // The token embedding table alone is 154 MB, above the 128 MB default binding limit,
  // so the device asks for everything the adapter offers for these two limits.
  const device = await adapter.requestDevice({
    // timestamp-query is only used when a pass is run with profiling on, shader-f16 only by fp16 weights.
    requiredFeatures: (["timestamp-query", "shader-f16"] as const).filter((feature) => adapter.features.has(feature)),
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      // The tiled matmul wants bigger workgroups and more workgroup storage than the defaults
      // (256 invocations, 16,384 bytes).
      maxComputeInvocationsPerWorkgroup: Math.min(adapter.limits.maxComputeInvocationsPerWorkgroup, 1024),
      maxComputeWorkgroupStorageSize: Math.min(adapter.limits.maxComputeWorkgroupStorageSize, 32768),
    },
  });
  const info = adapter.info;
  const report: GpuReport = {
    userAgent: navigator.userAgent,
    adapter: {
      vendor: info.vendor,
      architecture: info.architecture,
      device: info.device,
      description: info.description,
      isFallbackAdapter: Boolean((info as { isFallbackAdapter?: boolean }).isFallbackAdapter ?? (adapter as { isFallbackAdapter?: boolean }).isFallbackAdapter),
    },
    shaderF16: adapter.features.has("shader-f16"),
    timestampQuery: adapter.features.has("timestamp-query"),
    features: [...adapter.features].sort(),
    adapterLimits: pickLimits(adapter.limits),
    deviceLimits: pickLimits(device.limits),
  };
  return { adapter, device, report };
}

export function describeAdapter(report: GpuReport): string {
  const a = report.adapter;
  return [a.vendor, a.architecture, a.device, a.description].filter(Boolean).join(" / ") + (a.isFallbackAdapter ? " (software fallback)" : "");
}
