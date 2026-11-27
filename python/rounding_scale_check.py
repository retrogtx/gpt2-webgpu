"""How far a correct fp32 matmul lands from the exact answer at the model's largest elements.

Backs one decision in the comparison (withFp32RoundingScale in src/compare/compare.ts). For
the short prompt it takes the input PyTorch feeds to the MLP's second matmul in blocks 1 and
2, and computes that matmul three ways: exactly (float64), as PyTorch did (fp32), and in fp32
adding the products in the blocked kernel's order, 4 values of k per step into one running sum
per output, with fp32 weights and with int8 weights (the integer sum times the scale, as the
engine's int8 kernel does it). It prints the distance from exact at the largest element in
units of that element's fp32 spacing (ulp).

Run with: cd python && uv run rounding_scale_check.py
"""

import copy

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import dump_reference as dr
import quantize

f32 = np.float32


def blocked(x, w):
    """One row of x @ w in the blocked kernel's order."""
    acc = np.zeros(w.shape[1], f32)
    for kk in range(0, w.shape[0], 4):
        acc += ((w[kk] * x[kk] + w[kk + 1] * x[kk + 1]) + w[kk + 2] * x[kk + 2]) + w[kk + 3] * x[kk + 3]
    return acc


def main():
    torch.set_num_threads(1)
    tok = GPT2TokenizerFast.from_pretrained(dr.WEIGHTS, local_files_only=True)
    base = GPT2LMHeadModel.from_pretrained(dr.WEIGHTS, local_files_only=True).eval()
    ids = tok("Hello, I'm a language model,")["input_ids"]
    for layer in (1, 2):
        for precision in ("fp32", "int8"):
            model = copy.deepcopy(base)
            original = model.transformer.h[layer].mlp.c_proj.weight.detach().numpy().copy()
            if precision != "fp32":
                quantize.apply(model, copy.deepcopy(base).double(), precision)
            seen = {}
            proj = model.transformer.h[layer].mlp.c_proj
            handle = proj.register_forward_hook(lambda module, inputs, output: seen.update(x=inputs[0][0].numpy().copy(), y=output[0].numpy().copy()))
            with torch.no_grad():
                model(torch.tensor([ids]))
            handle.remove()
            x, y, bias = seen["x"], seen["y"], proj.bias.detach().numpy()
            if precision == "fp32":
                exact = x.astype(np.float64) @ original.astype(np.float64) + bias
                ordered = np.stack([blocked(row, original) + bias for row in x])
            else:
                q, scale, values = quantize.quantize(original, 0, "int8")
                exact = x.astype(np.float64) @ values + bias
                ordered = np.stack([blocked(row, q.astype(f32)) * scale + bias for row in x])
            at = np.unravel_index(np.abs(exact).argmax(), exact.shape)
            ulp = np.spacing(f32(abs(exact[at])))
            print(f"h.{layer}.mlp, {precision} weights: largest value {exact[at]:.2f}; PyTorch fp32 is {abs(y[at] - exact[at]) / ulp:.1f} ulp from exact, the blocked order {abs(ordered[at] - exact[at]) / ulp:.1f} ulp")


if __name__ == "__main__":
    main()
