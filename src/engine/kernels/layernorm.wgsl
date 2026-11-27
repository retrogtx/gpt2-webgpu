// out[r, :] = (x[r, :] - mean) / sqrt(var + eps) * gamma + beta, with the biased variance.
// One invocation per row.

struct Params {
  rows: u32,
  width: u32,
  eps: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x;
  if (row >= params.rows) {
    return;
  }
  let base = row * params.width;

  var sum = 0.0;
  for (var i = 0u; i < params.width; i++) {
    sum += x[base + i];
  }
  let mean = sum / f32(params.width);

  var sum_sq = 0.0;
  for (var i = 0u; i < params.width; i++) {
    let d = x[base + i] - mean;
    sum_sq += d * d;
  }
  let inv_std = 1.0 / sqrt(sum_sq / f32(params.width) + params.eps);

  for (var i = 0u; i < params.width; i++) {
    out[base + i] = (x[base + i] - mean) * inv_std * gamma[i] + beta[i];
  }
}
