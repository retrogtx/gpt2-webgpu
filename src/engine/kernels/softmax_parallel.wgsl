// out[r, :] = softmax(x[r, :]), computed with the row maximum subtracted first so exp never overflows.
// The same result as softmax.wgsl, with each row shared by a whole workgroup instead of
// walked by one invocation. Every invocation handles a short slice of the row: it finds its
// slice's maximum, the first invocation combines those into the row maximum, every
// invocation writes exp(x - max) for its slice and adds those up, the first combines the
// partial sums, and every invocation divides its slice by the total.
// One workgroup per row: dispatch (1, rows).

struct Params {
  rows: u32,
  width: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

const SPLIT: u32 = 64u; // invocations sharing one row

var<workgroup> partial: array<f32, SPLIT>;
var<workgroup> combined: f32;

@compute @workgroup_size(SPLIT)
fn main(@builtin(local_invocation_index) local: u32, @builtin(workgroup_id) group: vec3<u32>) {
  let base = group.y * params.width;
  let slice = (params.width + SPLIT - 1u) / SPLIT;
  let begin = min(local * slice, params.width);
  let end = min(begin + slice, params.width);

  // The first element stands in for an empty slice, so every partial is a real value of the row.
  var max_value = x[base];
  for (var i = begin; i < end; i++) {
    max_value = max(max_value, x[base + i]);
  }
  partial[local] = max_value;
  workgroupBarrier();
  if (local == 0u) {
    var row_max = partial[0];
    for (var s = 1u; s < SPLIT; s++) {
      row_max = max(row_max, partial[s]);
    }
    combined = row_max;
  }
  workgroupBarrier();
  let row_max = combined;

  var sum = 0.0;
  for (var i = begin; i < end; i++) {
    let e = exp(x[base + i] - row_max);
    out[base + i] = e;
    sum += e;
  }
  partial[local] = sum;
  workgroupBarrier();
  if (local == 0u) {
    var total = 0.0;
    for (var s = 0u; s < SPLIT; s++) {
      total += partial[s];
    }
    combined = total;
  }
  workgroupBarrier();
  let total = combined;

  for (var i = begin; i < end; i++) {
    out[base + i] = out[base + i] / total;
  }
}
