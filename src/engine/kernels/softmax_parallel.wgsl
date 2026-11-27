// out[r, :] = softmax(x[r, :]), computed with the row maximum subtracted first so exp never overflows.
// The same result as softmax.wgsl, with each row shared by a whole workgroup instead of
// walked by one invocation. Every invocation handles a short slice of the row: it finds its
// slice's maximum, the first invocation combines those into the row maximum, every
// invocation writes exp(x - max) for its slice and adds those up, the first combines the
// partial sums, and every invocation divides its slice by the total.
//
// The rows are attention scores: row r is query r % count of its head, the query's keys
// end at its own position, and every score after that is masked. Only the visible part is
// sliced and summed, and the masked part is written as zeros. So a row's arithmetic depends
// on its own position alone: it is the same, bit for bit, whether the row is computed in a
// pass of its own or with later rows beside it.
// One workgroup per row: dispatch (1, rows).

struct Params {
  rows: u32,
  width: u32,
  count: u32, // queries per head; query i sees the first width - count + i + 1 scores of its row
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
  let visible = params.width - params.count + group.y % params.count + 1u;
  let slice = (visible + SPLIT - 1u) / SPLIT;
  let begin = min(local * slice, visible);
  let end = min(begin + slice, visible);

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
  // The masked scores, shared out the same way.
  let masked = params.width - visible;
  let masked_slice = (masked + SPLIT - 1u) / SPLIT;
  let masked_begin = visible + min(local * masked_slice, masked);
  let masked_end = min(masked_begin + masked_slice, params.width);
  for (var i = masked_begin; i < masked_end; i++) {
    out[base + i] = 0.0;
  }
}
