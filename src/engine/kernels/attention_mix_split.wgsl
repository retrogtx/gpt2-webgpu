// out[i, h * head_dim + d] = sum_j probs[h, i, j] * v[j, h, d], built for one row (a decode step).
// The same result as attention_mix.wgsl and attention_mix_cached.wgsl, for both plans:
// row_stride and value_offset say where position j's value vector sits in the values
// buffer (the QKV projection's output in a full pass, a layer's cache with the KV cache).
//
// With one row there are only n_embd outputs, each a sum over every position so far: a long
// serial loop in few invocations. Three differences from those kernels. The sum over
// positions is shared: SPLIT invocations each add up a short slice of j and leave a partial
// sum in workgroup storage, and the first of them combines the partials. Each invocation
// computes 4 adjacent outputs, which are one vec4 of a value row, so every probability it
// loads is used 4 times. And the sum stops at the row's own position, since the
// probabilities after it are exactly zero.
//
// New row i sits at sequence position start + i. Dispatch (n_embd / 4 / ITEMS, count).

struct Params {
  count: u32,
  start: u32,
  n_head: u32,
  head_dim: u32,
  row_stride: u32, // f32s from one position's row to the next in values
  value_offset: u32, // f32s from the start of a row to its value vector
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

const SPLIT: u32 = 64u; // invocations sharing one item
const ITEMS: u32 = 4u; // items (4 adjacent outputs each) per workgroup

var<workgroup> partial: array<vec4<f32>, SPLIT * ITEMS>;

@compute @workgroup_size(SPLIT, ITEMS)
fn main(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let item = group.x * ITEMS + local.y;
  let i = group.y;
  let n4 = params.n_head * params.head_dim / 4u;
  let total = params.start + params.count;
  let limit = params.start + i + 1u;
  let slice = (limit + SPLIT - 1u) / SPLIT;
  let begin = min(local.x * slice, limit);
  let end = min(begin + slice, limit);

  var acc = vec4<f32>();
  if (item < n4) {
    let h = item * 4u / params.head_dim;
    let p_base = (h * params.count + i) * total;
    let v_base = params.value_offset / 4u + item;
    let stride = params.row_stride / 4u;
    for (var j = begin; j < end; j++) {
      acc += probs[p_base + j] * values[j * stride + v_base];
    }
  }
  partial[local.y * SPLIT + local.x] = acc;
  workgroupBarrier();

  if (local.x == 0u && item < n4) {
    var sum = vec4<f32>();
    for (var s = 0u; s < SPLIT; s++) {
      sum += partial[local.y * SPLIT + s];
    }
    out[i * n4 + item] = sum;
  }
}
