// Measurement only: how fast this GPU can read memory through WebGPU. Every invocation adds
// up one contiguous run of a large buffer and writes a single number, so the kernel does
// almost nothing but read.

struct Params {
  run: u32, // vec4s per invocation
  runs: u32,
  width: u32, // invocations per row of the dispatch
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

const GROUP: u32 = 64u; // invocations per workgroup

@compute @workgroup_size(GROUP)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.y * params.width + id.x;
  if (index >= params.runs) {
    return;
  }
  let base = index * params.run;
  var acc = vec4<f32>();
  for (var i = 0u; i < params.run; i++) {
    acc += data[base + i];
  }
  out[index] = acc.x + acc.y + acc.z + acc.w;
}
