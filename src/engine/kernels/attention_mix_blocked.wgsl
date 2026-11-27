// out[i, h * head_dim + d] = sum_j probs[h, i, j] * v[j, h, d], built for many rows (prefill).
// The same result as attention_mix.wgsl and attention_mix_cached.wgsl, for both plans:
// row_stride and value_offset say where position j's value vector sits in the values
// buffer (the QKV projection's output in a full pass, a layer's cache with the KV cache).
//
// With many rows this is a matrix product, probabilities times values, and it is blocked
// like matmul_blocked.wgsl: one invocation computes 4 rows by 4 adjacent outputs and keeps
// the 16 sums in registers. Each step loads one vec4 of a value row and 4 probabilities for
// 16 multiply-adds. The sum stops at the block's last position, since the probabilities
// after a row's own position are exactly zero.
//
// New row i sits at sequence position start + i. Dispatch (n_embd / 4 / 8, count / 4 / 8).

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

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let item = id.x;
  let row = id.y * 4u;
  let n4 = params.n_head * params.head_dim / 4u;
  if (item >= n4 || row >= params.count) {
    return;
  }
  let total = params.start + params.count;
  let limit = min(params.start + row + 4u, total);
  let h = item * 4u / params.head_dim;
  // Rows past the end repeat the last row; their results are not written.
  let last_row = params.count - 1u;
  let p0 = (h * params.count + row) * total;
  let p1 = (h * params.count + min(row + 1u, last_row)) * total;
  let p2 = (h * params.count + min(row + 2u, last_row)) * total;
  let p3 = (h * params.count + min(row + 3u, last_row)) * total;
  let v_base = params.value_offset / 4u + item;
  let stride = params.row_stride / 4u;

  var a0 = vec4<f32>();
  var a1 = vec4<f32>();
  var a2 = vec4<f32>();
  var a3 = vec4<f32>();
  for (var j = 0u; j < limit; j++) {
    let v = values[j * stride + v_base];
    a0 += probs[p0 + j] * v;
    a1 += probs[p1 + j] * v;
    a2 += probs[p2 + j] * v;
    a3 += probs[p3 + j] * v;
  }
  out[row * n4 + item] = a0;
  if (row + 1u < params.count) {
    out[(row + 1u) * n4 + item] = a1;
  }
  if (row + 2u < params.count) {
    out[(row + 2u) * n4 + item] = a2;
  }
  if (row + 3u < params.count) {
    out[(row + 3u) * n4 + item] = a3;
  }
}
