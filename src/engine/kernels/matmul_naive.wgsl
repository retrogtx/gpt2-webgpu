// out[r, n] = sum_k x[r, k] * w[k, n] + bias[n]
// The naive baseline: one invocation per output element, each walking the whole inner dimension.
//
// GPT-2's Conv1D layers store w as (k, n), so they are used as stored. The output head
// reuses the token embedding table, which is stored (n, k); weight_is_n_by_k selects that layout.

struct Params {
  rows: u32,
  k: u32,
  n: u32,
  weight_is_n_by_k: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let row = id.y;
  if (col >= params.n || row >= params.rows) {
    return;
  }
  let x_base = row * params.k;

  var acc = 0.0;
  if (params.weight_is_n_by_k == 0u) {
    for (var k = 0u; k < params.k; k++) {
      acc += x[x_base + k] * w[k * params.n + col];
    }
  } else {
    let w_base = col * params.k;
    for (var k = 0u; k < params.k; k++) {
      acc += x[x_base + k] * w[w_base + k];
    }
  }
  out[row * params.n + col] = acc + bias[col];
}
