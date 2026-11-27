// out[r, n] = sum_k x[r, k] * w[k, n] + bias[n], built for one row (a decode step).
//
// With one row there are only n outputs. One invocation per output would walk all of k
// alone, a long serial loop, while most of the GPU has nothing to do. Here SPLIT invocations
// share the work: each sums its own short slice of k and leaves the partial sum in workgroup
// storage, and after a barrier the first of them adds the partials up.
//
// Weights stored (k, n): one vec4 of w holds 4 adjacent outputs for one k, so a workgroup
// item is 4 outputs and 4 consecutive k make a 4 x 4 matrix that multiplies 4 values of x.
// Weights stored (n, k), as the output head's table is: a workgroup item is one output, a
// dot product of two contiguous runs.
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

const SPLIT: u32 = 64u; // invocations sharing one item
const ITEMS: u32 = 4u; // items per workgroup

var<workgroup> partial: array<vec4<f32>, SPLIT * ITEMS>;

@compute @workgroup_size(SPLIT, ITEMS)
fn main(@builtin(local_invocation_id) local: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
  let item = group.x * ITEMS + local.y;
  let row = group.y;
  let k4 = params.k / 4u;
  let n4 = params.n / 4u;
  let slice = (k4 + SPLIT - 1u) / SPLIT;
  let begin = min(local.x * slice, k4);
  let end = min(begin + slice, k4);
  let x_base = row * k4;

  var acc = vec4<f32>();
  if (params.weight_is_n_by_k == 0u) {
    if (item < n4) {
      for (var i = begin; i < end; i++) {
        let base = i * 4u * n4 + item;
        acc += mat4x4<f32>(w[base], w[base + n4], w[base + 2u * n4], w[base + 3u * n4]) * x[x_base + i];
      }
    }
  } else if (item < params.n) {
    let w_base = item * k4;
    for (var i = begin; i < end; i++) {
      acc.x += dot(x[x_base + i], w[w_base + i]);
    }
  }
  partial[local.y * SPLIT + local.x] = acc;
  workgroupBarrier();

  if (local.x == 0u) {
    var total = vec4<f32>();
    for (var s = 0u; s < SPLIT; s++) {
      total += partial[local.y * SPLIT + s];
    }
    if (params.weight_is_n_by_k == 0u) {
      if (item < n4) {
        for (var c = 0u; c < 4u; c++) {
          out[row * params.n + item * 4u + c] = total[c] + bias[item * 4u + c];
        }
      }
    } else if (item < params.n) {
      out[row * params.n + item] = total.x + bias[item];
    }
  }
}
