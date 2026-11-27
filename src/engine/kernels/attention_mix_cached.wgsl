// The KV-cache form of attention_mix.wgsl: the value vectors come from the cache.
//
// out[i, h * head_dim + d] = sum_j probs[h, i, j] * v[j, h, d], for the new rows i only,
// with j running over all start + count positions.
// One invocation per output element.

struct Params {
  count: u32,
  start: u32,
  n_head: u32,
  head_dim: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> kv: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let i = id.y;
  let n_embd = params.n_head * params.head_dim;
  if (c >= n_embd || i >= params.count) {
    return;
  }
  let total = params.start + params.count;
  let h = c / params.head_dim;
  let p_base = (h * params.count + i) * total;
  let v_offset = n_embd + c;

  var acc = 0.0;
  for (var j = 0u; j < total; j++) {
    acc += probs[p_base + j] * kv[j * 2u * n_embd + v_offset];
  }
  out[i * n_embd + c] = acc;
}
