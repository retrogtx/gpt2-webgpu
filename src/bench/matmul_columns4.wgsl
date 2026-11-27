// Measurement only: one invocation computes 4 adjacent columns of one row. Each step loads
// one x and one vec4 of w, for 4 multiply-adds. Sits between the naive kernel (1 output per
// invocation) and the blocked kernel (16).

struct Params {
  rows: u32,
  k: u32,
  n: u32,
  weight_is_n_by_k: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x * 4u;
  let row = id.y;
  if (col >= params.n || row >= params.rows) {
    return;
  }
  let n4 = params.n / 4u;
  let x_base = row * params.k;
  var a = vec4<f32>();
  for (var k = 0u; k < params.k; k++) {
    a += x[x_base + k] * w[k * n4 + id.x];
  }
  for (var c = 0u; c < 4u; c++) {
    out[row * params.n + col + c] = a[c] + bias[col + c];
  }
}
