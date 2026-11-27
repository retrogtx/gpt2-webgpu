// kv[start + i, :] = the key and value halves of qkv[i, :]
// Appends the keys and values of the rows just projected to this layer's cache. A cache
// row holds the key (n_embd wide) followed by the value (n_embd wide) of one position.
// One invocation per element written.

struct Params {
  start: u32,
  count: u32,
  n_embd: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> kv: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let e = id.x;
  let i = id.y;
  let width = 2u * params.n_embd;
  if (e >= width || i >= params.count) {
    return;
  }
  kv[(params.start + i) * width + e] = qkv[i * 3u * params.n_embd + params.n_embd + e];
}
