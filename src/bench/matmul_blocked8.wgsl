// Measurement only: the blocked kernel with 8 rows x 4 columns per invocation instead of
// 4 x 4, for weights stored (k, n). Each step loads 12 vec4s for 128 multiply-adds.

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
  let col = id.x * 4u;
  let row = id.y * 8u;
  if (col >= params.n || row >= params.rows) {
    return;
  }
  let k4 = params.k / 4u;
  let n4 = params.n / 4u;
  let last_row = params.rows - 1u;
  var base: array<u32, 8>;
  for (var r = 0u; r < 8u; r++) {
    base[r] = min(row + r, last_row) * k4;
  }
  var a: array<vec4<f32>, 8>;
  for (var kk = 0u; kk < k4; kk++) {
    let wb = kk * 4u * n4 + id.x;
    let m = mat4x4<f32>(w[wb], w[wb + n4], w[wb + 2u * n4], w[wb + 3u * n4]);
    a[0] += m * x[base[0] + kk];
    a[1] += m * x[base[1] + kk];
    a[2] += m * x[base[2] + kk];
    a[3] += m * x[base[3] + kk];
    a[4] += m * x[base[4] + kk];
    a[5] += m * x[base[5] + kk];
    a[6] += m * x[base[6] + kk];
    a[7] += m * x[base[7] + kk];
  }
  for (var r = 0u; r < 8u; r++) {
    if (row + r < params.rows) {
      for (var c = 0u; c < 4u; c++) {
        out[(row + r) * params.n + col + c] = a[r][c] + bias[col + c];
      }
    }
  }
}
