// Measurement only: the blocked kernel with 4 rows x 8 columns per invocation, for weights
// stored (k, n). Each step loads 12 vec4s for 128 multiply-adds.

struct Params {
  rows: u32,
  k: u32,
  n: u32,
  weight_is_n_by_k: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x * 8u;
  let row = id.y * 4u;
  if (col >= params.n || row >= params.rows) {
    return;
  }
  let k4 = params.k / 4u;
  let n4 = params.n / 4u;
  let last_row = params.rows - 1u;
  let x0 = row * k4;
  let x1 = min(row + 1u, last_row) * k4;
  let x2 = min(row + 2u, last_row) * k4;
  let x3 = min(row + 3u, last_row) * k4;
  var a0 = vec4<f32>();
  var a1 = vec4<f32>();
  var a2 = vec4<f32>();
  var a3 = vec4<f32>();
  var b0 = vec4<f32>();
  var b1 = vec4<f32>();
  var b2 = vec4<f32>();
  var b3 = vec4<f32>();
  for (var kk = 0u; kk < k4; kk++) {
    let wb = kk * 4u * n4 + id.x * 2u;
    let m = mat4x4<f32>(w[wb], w[wb + n4], w[wb + 2u * n4], w[wb + 3u * n4]);
    let m2 = mat4x4<f32>(w[wb + 1u], w[wb + n4 + 1u], w[wb + 2u * n4 + 1u], w[wb + 3u * n4 + 1u]);
    let v0 = x[x0 + kk];
    let v1 = x[x1 + kk];
    let v2 = x[x2 + kk];
    let v3 = x[x3 + kk];
    a0 += m * v0;
    a1 += m * v1;
    a2 += m * v2;
    a3 += m * v3;
    b0 += m2 * v0;
    b1 += m2 * v1;
    b2 += m2 * v2;
    b3 += m2 * v3;
  }
  let sums = mat4x4<f32>(a0, a1, a2, a3);
  let sums2 = mat4x4<f32>(b0, b1, b2, b3);
  for (var r = 0u; r < 4u; r++) {
    if (row + r < params.rows) {
      for (var c = 0u; c < 4u; c++) {
        out[(row + r) * params.n + col + c] = sums[r][c] + bias[col + c];
        out[(row + r) * params.n + col + 4u + c] = sums2[r][c] + bias[col + 4u + c];
      }
    }
  }
}
