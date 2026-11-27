// scores[h, i, j] = dot(q[i, h, :], k[j, h, :]) / sqrt(head_dim) for j <= i, and the most
// negative float for j > i so the softmax gives future positions exactly zero weight.
//
// qkv is the output of the QKV projection: each row holds q, then k, then v, each n_embd
// wide, and each of those is split into n_head consecutive chunks of head_dim.
// One invocation per output element.

struct Params {
  seq_len: u32,
  n_head: u32,
  head_dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;

const MASKED = -3.4028234663852886e38;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let j = id.x;
  let i = id.y;
  let h = id.z;
  let t = params.seq_len;
  if (j >= t || i >= t || h >= params.n_head) {
    return;
  }
  let out_index = (h * t + i) * t + j;
  if (j > i) {
    scores[out_index] = MASKED;
    return;
  }
  let n_embd = params.n_head * params.head_dim;
  let q_base = i * 3u * n_embd + h * params.head_dim;
  let k_base = j * 3u * n_embd + n_embd + h * params.head_dim;

  var acc = 0.0;
  for (var d = 0u; d < params.head_dim; d++) {
    acc += qkv[q_base + d] * qkv[k_base + d];
  }
  scores[out_index] = acc / sqrt(f32(params.head_dim));
}
