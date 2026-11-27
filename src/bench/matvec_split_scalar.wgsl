// Measurement only: the split matrix-times-vector kernel with scalar loads and both weight
// layouts, so the effect of the layout (stride) and of the invocation count (SPLIT) can be
// measured one at a time, with nothing else changing. SPLIT = 1 is the naive kernel.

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

const SPLIT: u32 = 16u;
const OUTPUTS: u32 = 4u;

var<workgroup> partial: array<f32, SPLIT * OUTPUTS>;

@compute @workgroup_size(SPLIT, OUTPUTS)
fn main(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let col = group.x * OUTPUTS + local.y;
  let row = group.y;
  let slice = (params.k + SPLIT - 1u) / SPLIT;
  let begin = min(local.x * slice, params.k);
  let end = min(begin + slice, params.k);

  var acc = 0.0;
  if (col < params.n) {
    let x_base = row * params.k;
    if (params.weight_is_n_by_k == 0u) {
      for (var k = begin; k < end; k++) {
        acc += x[x_base + k] * w[k * params.n + col];
      }
    } else {
      let w_base = col * params.k;
      for (var k = begin; k < end; k++) {
        acc += x[x_base + k] * w[w_base + k];
      }
    }
  }
  partial[local.y * SPLIT + local.x] = acc;
  workgroupBarrier();

  if (local.x == 0u && col < params.n) {
    var total = 0.0;
    for (var s = 0u; s < SPLIT; s++) {
      total += partial[local.y * SPLIT + s];
    }
    out[row * params.n + col] = total + bias[col];
  }
}
