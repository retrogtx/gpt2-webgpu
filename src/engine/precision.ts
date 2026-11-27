import type { Storage } from "../model/quantize.ts";

/**
 * The kernels are written for fp32 weights. For fp16 and int8 the same source is
 * specialized here rather than kept as a second and third copy: the weight buffer's
 * declaration changes, every load of a weight goes through a function that converts it to
 * fp32, and for int8 each output is multiplied by its scale before the bias is added.
 * Everything else in a kernel, the arithmetic included, stays fp32 and stays as written.
 *
 * int8 weights are packed four to a u32, which is how WGSL can hold them at all, and
 * unpack4xI8 turns one u32 back into four integers. It is one of the packed 4x8 integer
 * builtins, a WGSL language feature rather than a device feature.
 */

const F16 = "enable f16;\n";
const PACKED = "requires packed_4x8_integer_dot_product;\n";

function replace(code: string, pattern: string | RegExp, replacement: string, what: string): string {
  const next = typeof pattern === "string" ? code.split(pattern).join(replacement) : code.replace(pattern, replacement);
  if (next === code) throw new Error("The kernel has no " + what + " to specialize");
  return next;
}

const OUT = "@group(0) @binding(4) var<storage, read_write> out: array<f32>;";
// The scales take binding 4 and the output moves up, so every input still precedes the output.
const SCALE_AND_OUT = "@group(0) @binding(4) var<storage, read> scale: array<f32>;\n@group(0) @binding(5) var<storage, read_write> out: array<f32>;";

/**
 * A matmul kernel that reads its weights as vec4s of 4 adjacent elements (matmul_blocked,
 * matvec_split), for another precision.
 */
export function matmulForPrecision(code: string, storage: Storage): string {
  if (storage === "fp32") return code;
  const fp16 = storage === "fp16";
  // Loads first, so the function added next is not rewritten into a call to itself.
  code = replace(code, /\bw\[([^\]]+)\]/g, "weight($1)", "weight load");
  code = replace(
    code,
    "@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;",
    fp16
      ? "@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;\nfn weight(i: u32) -> vec4<f32> {\n  return vec4<f32>(w[i]);\n}"
      : "@group(0) @binding(2) var<storage, read> w: array<u32>;\nfn weight(i: u32) -> vec4<f32> {\n  return vec4<f32>(unpack4xI8(w[i]));\n}",
    "weight declaration",
  );
  if (fp16) return F16 + code;
  code = replace(code, OUT, SCALE_AND_OUT, "output declaration");
  return PACKED + replace(code, / \+ bias\[([^\]]+)\]/g, " * scale[$1] + bias[$1]", "bias add");
}

/** The embedding kernel for a token table in another precision. */
export function embeddingForPrecision(code: string, storage: Storage): string {
  if (storage === "fp32") return code;
  const fp16 = storage === "fp16";
  code = replace(code, "wte[tokens[t] * params.n_embd + c]", "token_weight(tokens[t], c)", "token load");
  code = replace(
    code,
    "@group(0) @binding(2) var<storage, read> wte: array<f32>;",
    fp16
      ? "@group(0) @binding(2) var<storage, read> wte: array<f16>;\nfn token_weight(token: u32, c: u32) -> f32 {\n  return f32(wte[token * params.n_embd + c]);\n}"
      : "@group(0) @binding(2) var<storage, read> wte: array<u32>;\nfn token_weight(token: u32, c: u32) -> f32 {\n  let i = token * params.n_embd + c;\n  return f32(unpack4xI8(wte[i / 4u])[i % 4u]) * scale[token];\n}",
    "token table declaration",
  );
  return fp16 ? F16 + code : PACKED + replace(code, OUT, SCALE_AND_OUT, "output declaration");
}
