// The KV-cache form of attention_scores.wgsl. Only the new rows have queries; the keys of
// every position so far come from the cache.
//
// scores[h, i, j] = dot(q[i, h, :], k[j, h, :]) / sqrt(head_dim) for j <= start + i, where
// new row i sits at sequence position start + i and j runs over all start + count
// positions. Later positions get the most negative float, as in the uncached kernel.
// One invocation per output element.

struct Params {
  count: u32,
  start: u32,
  n_head: u32,
  head_dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kv: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

const MASKED = -3.4028234663852886e38;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let j = id.x;
  let i = id.y;
  let h = id.z;
  let total = params.start + params.count;
  if (j >= total || i >= params.count || h >= params.n_head) {
    return;
  }
  let out_index = (h * params.count + i) * total + j;
  if (j > params.start + i) {
    scores[out_index] = MASKED;
    return;
  }
  let n_embd = params.n_head * params.head_dim;
  let q_base = i * 3u * n_embd + h * params.head_dim;
  let k_base = j * 2u * n_embd + h * params.head_dim;

  var acc = 0.0;
  for (var d = 0u; d < params.head_dim; d++) {
    acc += qkv[q_base + d] * kv[k_base + d];
  }
  scores[out_index] = acc / sqrt(f32(params.head_dim));
}
