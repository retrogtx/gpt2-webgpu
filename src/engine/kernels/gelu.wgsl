// GPT-2's activation ("gelu_new"): the tanh approximation of GELU, not the exact erf form.
// out = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))

struct Params {
  count: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

const SQRT_2_OVER_PI = 0.7978845608028654;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) {
    return;
  }
  let v = x[i];
  // tanh on this backend overflows to NaN once its argument passes about 44 (it is evaluated
  // through exp), and real activations reach arguments in the hundreds. In fp32 tanh(10) is
  // already exactly 1, so clamping the argument changes no result and removes the overflow.
  let inner = clamp(SQRT_2_OVER_PI * (v + 0.044715 * v * v * v), -10.0, 10.0);
  out[i] = 0.5 * v * (1.0 + tanh(inner));
}
