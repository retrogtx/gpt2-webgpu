// out[i, h * head_dim + d] = sum_j probs[h, i, j] * v[j, h, d]
// Each position's output is the attention-weighted sum of every position's value vector,
// written with the heads already merged back into one n_embd-wide row.
// One invocation per output element.

struct Params {
  seq_len: u32,
  n_head: u32,
  head_dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> qkv: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let i = id.y;
  let t = params.seq_len;
  let n_embd = params.n_head * params.head_dim;
  if (c >= n_embd || i >= t) {
    return;
  }
  let h = c / params.head_dim;
  let p_base = (h * t + i) * t;
  let v_offset = 2u * n_embd + c;

  var acc = 0.0;
  for (var j = 0u; j < t; j++) {
    acc += probs[p_base + j] * qkv[j * 3u * n_embd + v_offset];
  }
  out[i * n_embd + c] = acc;
}
