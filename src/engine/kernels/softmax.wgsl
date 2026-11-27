// out[r, :] = softmax(x[r, :]), computed with the row maximum subtracted first so exp never overflows.
// One invocation per row.

struct Params {
  rows: u32,
  width: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let row = id.x;
  if (row >= params.rows) {
    return;
  }
  let base = row * params.width;

  var max_value = x[base];
  for (var i = 1u; i < params.width; i++) {
    max_value = max(max_value, x[base + i]);
  }
  var sum = 0.0;
  for (var i = 0u; i < params.width; i++) {
    sum += exp(x[base + i] - max_value);
  }
  for (var i = 0u; i < params.width; i++) {
    out[base + i] = exp(x[base + i] - max_value) / sum;
  }
}
