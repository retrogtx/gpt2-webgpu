// out[r, :] = (x[r, :] - mean) / sqrt(var + eps) * gamma + beta, with the biased variance.
// The same result as layernorm.wgsl, with each row shared by a whole workgroup instead of
// walked by one invocation. Every invocation handles a short slice of the row: it adds up
// its slice, the first invocation combines the partial sums into the mean, every invocation
// adds up its slice's squared deviations, the first combines those into the scale, and
// every invocation writes its slice of the output.
// One workgroup per row: dispatch (1, rows).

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

const SPLIT: u32 = 64u; // invocations sharing one row

var<workgroup> partial: array<f32, SPLIT>;
var<workgroup> combined: f32;

@compute @workgroup_size(SPLIT)
fn main(@builtin(local_invocation_index) local: u32, @builtin(workgroup_id) group: vec3<u32>) {
  let base = group.y * params.width;
  let slice = (params.width + SPLIT - 1u) / SPLIT;
  let begin = min(local * slice, params.width);
  let end = min(begin + slice, params.width);

  var sum = 0.0;
  for (var i = begin; i < end; i++) {
    sum += x[base + i];
  }
  partial[local] = sum;
  workgroupBarrier();
  if (local == 0u) {
    var total = 0.0;
    for (var s = 0u; s < SPLIT; s++) {
      total += partial[s];
    }
    combined = total / f32(params.width);
  }
  workgroupBarrier();
  let mean = combined;

  var sum_sq = 0.0;
  for (var i = begin; i < end; i++) {
    let d = x[base + i] - mean;
    sum_sq += d * d;
  }
  partial[local] = sum_sq;
  workgroupBarrier();
  if (local == 0u) {
    var total = 0.0;
    for (var s = 0u; s < SPLIT; s++) {
      total += partial[s];
    }
    combined = 1.0 / sqrt(total / f32(params.width) + params.eps);
  }
  workgroupBarrier();
  let inv_std = combined;

  for (var i = begin; i < end; i++) {
    out[base + i] = (x[base + i] - mean) * inv_std * gamma[i] + beta[i];
  }
}
