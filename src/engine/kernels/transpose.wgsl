// copy[n, k] = source[k, n]. Run once per weight matrix when a kernel asks for the
// transposed layout.

struct Params {
  k: u32,
  n: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> copy: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let k = id.y;
  if (col >= params.n || k >= params.k) {
    return;
  }
  copy[col * params.k + k] = source[k * params.n + col];
}
