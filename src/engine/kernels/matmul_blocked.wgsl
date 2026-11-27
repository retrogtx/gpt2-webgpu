// out[r, n] = sum_k x[r, k] * w[k, n] + bias[n]
// Register blocking: one invocation computes a 4 x 4 block of the output (4 rows, 4 columns)
// and keeps all 16 running sums in registers. Each step of its loop covers 4 values of k and
// loads 8 vec4s, 4 from x and 4 from w, for 64 multiply-adds: 8 multiply-adds per value
// loaded, where the naive kernel gets half of one.
//
// Same bindings and Params as matmul_naive.wgsl, read as vec4s. k must be a multiple of 4,
// and so must n unless the weights are stored (n, k).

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
  let row = id.y * 4u;
  if (col >= params.n || row >= params.rows) {
    return;
  }
  let k4 = params.k / 4u;
  // Rows past the end repeat the last row; their results are not written.
  let last_row = params.rows - 1u;
  let x0 = row * k4;
  let x1 = min(row + 1u, last_row) * k4;
  let x2 = min(row + 2u, last_row) * k4;
  let x3 = min(row + 3u, last_row) * k4;

  // sums[r][c] is the running sum for output (row + r, col + c).
  var sums: mat4x4<f32>;
  if (params.weight_is_n_by_k == 0u) {
    // w is (k, n): one vec4 holds this block's 4 columns for one k, so 4 consecutive k
    // make a 4 x 4 matrix, and each row's 4 values of x multiply it in one go.
    let n4 = params.n / 4u;
    var a0 = vec4<f32>();
    var a1 = vec4<f32>();
    var a2 = vec4<f32>();
    var a3 = vec4<f32>();
    for (var kk = 0u; kk < k4; kk++) {
      let base = kk * 4u * n4 + id.x;
      let m = mat4x4<f32>(w[base], w[base + n4], w[base + 2u * n4], w[base + 3u * n4]);
      a0 += m * x[x0 + kk];
      a1 += m * x[x1 + kk];
      a2 += m * x[x2 + kk];
      a3 += m * x[x3 + kk];
    }
    sums = mat4x4<f32>(a0, a1, a2, a3);
  } else {
    // w is (n, k): each column's weights are contiguous, so every output is a dot product
    // of two contiguous runs. b[c] collects column c's sums for the 4 rows.
    let last_col = params.n - 1u;
    let w0 = col * k4;
    let w1 = min(col + 1u, last_col) * k4;
    let w2 = min(col + 2u, last_col) * k4;
    let w3 = min(col + 3u, last_col) * k4;
    var b0 = vec4<f32>();
    var b1 = vec4<f32>();
    var b2 = vec4<f32>();
    var b3 = vec4<f32>();
    for (var kk = 0u; kk < k4; kk++) {
      let m = mat4x4<f32>(x[x0 + kk], x[x1 + kk], x[x2 + kk], x[x3 + kk]);
      b0 += w[w0 + kk] * m;
      b1 += w[w1 + kk] * m;
      b2 += w[w2 + kk] * m;
      b3 += w[w3 + kk] * m;
    }
    sums = transpose(mat4x4<f32>(b0, b1, b2, b3));
  }

  for (var r = 0u; r < 4u; r++) {
    if (row + r < params.rows) {
      for (var c = 0u; c < 4u; c++) {
        if (col + c < params.n) {
          out[(row + r) * params.n + col + c] = sums[r][c] + bias[col + c];
        }
      }
    }
  }
}
