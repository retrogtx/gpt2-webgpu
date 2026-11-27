// out[t, c] = wte[tokens[t], c] + wpe[position_offset + t, c]
// Row t of the output is the token at sequence position position_offset + t. A full forward
// pass uses offset 0; the KV-cache path embeds only the new tokens, which start later.
// One invocation per output element.

struct Params {
  count: u32,
  n_embd: u32,
  position_offset: u32,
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
  if (c >= params.n_embd || t >= params.count) {
    return;
  }
  out[t * params.n_embd + c] = wte[tokens[t] * params.n_embd + c] + wpe[(params.position_offset + t) * params.n_embd + c];
}
