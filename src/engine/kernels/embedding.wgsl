// out[t, c] = wte[tokens[t], c] + wpe[t, c]
// One invocation per output element.

struct Params {
  seq_len: u32,
  n_embd: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> wte: array<f32>;
@group(0) @binding(3) var<storage, read> wpe: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= params.n_embd || t >= params.seq_len) {
    return;
  }
  out[t * params.n_embd + c] = wte[tokens[t] * params.n_embd + c] + wpe[t * params.n_embd + c];
}
