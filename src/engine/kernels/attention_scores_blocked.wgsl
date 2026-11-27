// scores[h, i, j] = dot(q[i, h, :], k[j, h, :]) / sqrt(head_dim) for j <= start + i, and the
// most negative float after that, built for many rows (prefill).
// The same result as attention_scores.wgsl and attention_scores_cached.wgsl, for both plans:
// row_stride and key_offset say where position j's key sits in the keys buffer (the QKV
// projection's output in a full pass, a layer's cache with the KV cache).
//
// With many rows this is a matrix product, queries times keys, and it is blocked like
// matmul_blocked.wgsl: one invocation computes 4 queries by 4 keys for one head and keeps
// the 16 sums in registers. Each step loads 4 vec4s of queries and 4 of keys for 64
// multiply-adds. A block that lies wholly after its queries' positions is not computed.
//
// New row i sits at sequence position start + i. Dispatch ((start + count) / 4 / 8, count / 4 / 8, n_head).

struct Params {
  count: u32,
  start: u32,
  n_head: u32,
  head_dim: u32,
  row_stride: u32, // f32s from one position's row to the next in keys
  key_offset: u32, // f32s from the start of a row to its key
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

const MASKED = -3.4028234663852886e38;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x * 4u;
  let row = id.y * 4u;
  let h = id.z;
  let total = params.start + params.count;
  if (col >= total || row >= params.count || h >= params.n_head) {
    return;
  }
  let n_embd = params.n_head * params.head_dim;
  let d4 = params.head_dim / 4u;
  // sums[r][c] is the running sum for query row + r and key col + c.
  var sums: mat4x4<f32>;
  if (col <= params.start + row + 3u) {
    // Queries and keys past the end repeat the last one; their results are not written.
    let last_row = params.count - 1u;
    let last_col = total - 1u;
    let q_stride = 3u * n_embd / 4u;
    let q_head = h * d4;
    let q0 = row * q_stride + q_head;
    let q1 = min(row + 1u, last_row) * q_stride + q_head;
    let q2 = min(row + 2u, last_row) * q_stride + q_head;
    let q3 = min(row + 3u, last_row) * q_stride + q_head;
    let k_stride = params.row_stride / 4u;
    let k_head = params.key_offset / 4u + h * d4;
    let k0 = col * k_stride + k_head;
    let k1 = min(col + 1u, last_col) * k_stride + k_head;
    let k2 = min(col + 2u, last_col) * k_stride + k_head;
    let k3 = min(col + 3u, last_col) * k_stride + k_head;
    var a0 = vec4<f32>();
    var a1 = vec4<f32>();
    var a2 = vec4<f32>();
    var a3 = vec4<f32>();
    for (var d = 0u; d < d4; d++) {
      // A vector times a matrix is its dot product with each column, so a0 collects query 0 against the 4 keys.
      let m = mat4x4<f32>(keys[k0 + d], keys[k1 + d], keys[k2 + d], keys[k3 + d]);
      a0 += qkv[q0 + d] * m;
      a1 += qkv[q1 + d] * m;
      a2 += qkv[q2 + d] * m;
      a3 += qkv[q3 + d] * m;
    }
    sums = mat4x4<f32>(a0, a1, a2, a3);
  }

  let scale = sqrt(f32(params.head_dim));
  for (var r = 0u; r < 4u; r++) {
    let i = row + r;
    if (i < params.count) {
      for (var c = 0u; c < 4u; c++) {
        let j = col + c;
        if (j < total) {
          var value = MASKED;
          if (j <= params.start + i) {
            value = sums[r][c] / scale;
          }
          scores[(h * params.count + i) * total + j] = value;
        }
      }
    }
  }
}
