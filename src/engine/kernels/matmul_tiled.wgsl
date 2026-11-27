// out[r, n] = sum_k x[r, k] * w[k, n] + bias[n]
// The classic tiled matmul. A workgroup of TILE x TILE invocations computes a TILE x TILE
// block of the output. The inner dimension is walked DEPTH values at a time: the workgroup
// first copies a TILE x DEPTH piece of x and a DEPTH x TILE piece of w into workgroup
// storage, each invocation loading DEPTH / TILE values of each, and after a barrier every
// invocation reads its row of the x piece and its column of the w piece from there. Each
// value fetched from the big buffers is used TILE times.
//
// Same bindings and Params as matmul_naive.wgsl.

struct Params {
  rows: u32,
  k: u32,
  n: u32,
  weight_is_n_by_k: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const TILE: u32 = 16u;
const DEPTH: u32 = 16u; // a multiple of TILE

var<workgroup> x_tile: array<f32, TILE * DEPTH>; // [row in tile][k in piece]
var<workgroup> w_tile: array<f32, DEPTH * TILE>; // [k in piece][column in tile]

@compute @workgroup_size(TILE, TILE)
fn main(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let col = group.x * TILE + local.x;
  let row = group.y * TILE + local.y;
  let pieces = (params.k + DEPTH - 1u) / DEPTH;

  var acc = 0.0;
  for (var p = 0u; p < pieces; p++) {
    // This invocation's share of the loading: x[row, kx] and w[kw, col].
    for (var j = 0u; j < DEPTH; j += TILE) {
      let kx = p * DEPTH + j + local.x;
      let kw = p * DEPTH + j + local.y;
      var x_value = 0.0;
      if (row < params.rows && kx < params.k) {
        x_value = x[row * params.k + kx];
      }
      var w_value = 0.0;
      if (col < params.n && kw < params.k) {
        if (params.weight_is_n_by_k == 0u) {
          w_value = w[kw * params.n + col];
        } else {
          w_value = w[col * params.k + kw];
        }
      }
      x_tile[local.y * DEPTH + j + local.x] = x_value;
      w_tile[(j + local.y) * TILE + local.x] = w_value;
    }
    workgroupBarrier();

    for (var i = 0u; i < DEPTH; i++) {
      acc += x_tile[local.y * DEPTH + i] * w_tile[i * TILE + local.x];
    }
    workgroupBarrier();
  }
  if (row < params.rows && col < params.n) {
    out[row * params.n + col] = acc + bias[col];
  }
}
