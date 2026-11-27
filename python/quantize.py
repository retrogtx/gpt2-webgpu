"""Weight quantization for the reference scripts.

The rules are the same as in src/model/quantize.ts, and the two are held to each other
by SHA-256: every script that quantizes records a digest of each quantized tensor, and
pnpm compare checks that the engine's quantized weights on the GPU have the same digests.

fp16: every weight rounded to the nearest half-precision float.
int8: q = round(w / scale) clamped to -127..127, with scale = max|w| / 127 taken over one
output's weights (one row of the matrix in the usual (out, in) sense) or, for
int8-tensor, over the whole matrix. The stored weight is the int8 q; its value is q * scale.

A precision says how the 48 block matrices are stored and how the token table is stored.
int8-mixed keeps the table, which is both the embedding and the output head, in fp16:
python/int8_scale_choices.py shows that nearly all of int8's quality loss is in the table.
"""

import hashlib

import numpy as np
import torch

# precision: (how the block matrices are stored, how the token table is stored)
STORAGE = {
    "fp16": ("fp16", "fp16"),
    "int8": ("int8", "int8"),
    "int8-tensor": ("int8-tensor", "int8-tensor"),
    "int8-mixed": ("int8", "fp16"),
}
PRECISIONS = tuple(STORAGE)


def matrices(model):
    """Every matrix a matmul reads, as (name, parameter, axis along which one output's weights run)."""
    t = model.transformer
    out = []
    for i, block in enumerate(t.h):
        # Conv1D weights are (in, out): the weights of output n are column n.
        out.append((f"h.{i}.attn.c_attn.weight", block.attn.c_attn.weight, 0))
        out.append((f"h.{i}.attn.c_proj.weight", block.attn.c_proj.weight, 0))
        out.append((f"h.{i}.mlp.c_fc.weight", block.mlp.c_fc.weight, 0))
        out.append((f"h.{i}.mlp.c_proj.weight", block.mlp.c_proj.weight, 0))
    # The embedding table is also the output head, (vocab, n_embd): the weights of output n are row n.
    out.append(("wte.weight", t.wte.weight, 1))
    return out


def quantize(w, axis, storage):
    """Returns (stored array, one scale per output or None, the values the stored array stands for in float64)."""
    if storage == "fp16":
        half = w.astype(np.float16)
        return half, None, half.astype(np.float64)
    peak = np.abs(w).max(axis=axis if storage == "int8" else None, keepdims=True)
    scale = (peak / np.float32(127)).astype(np.float32)
    scale[scale == 0] = 1
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    # One scale per output either way, so the engine's kernels do not care which rule made them.
    per_output = scale.reshape(-1) if storage == "int8" else np.full(w.shape[1 - axis], scale.item(), dtype=np.float32)
    return q, np.ascontiguousarray(per_output), q.astype(np.float64) * scale.astype(np.float64)


def apply(model, model64, precision):
    """Replaces every matmul weight of both models with its quantized value. Returns {name: sha256 of the stored bytes}."""
    digests = {}
    blocks, table = STORAGE[precision]
    for (name, param, axis), (_, param64, _) in zip(matrices(model), matrices(model64)):
        w = param.detach().numpy().copy()
        stored, scale, exact = quantize(w, axis, table if name == "wte.weight" else blocks)
        if scale is None:
            value32 = stored.astype(np.float32)
        else:
            shape = (1, -1) if axis == 0 else (-1, 1)
            # What the engine computes for one weight: the int8 as fp32 times the fp32 scale.
            value32 = stored.astype(np.float32) * scale.reshape(shape)
        with torch.no_grad():
            param.copy_(torch.from_numpy(value32))
            param64.copy_(torch.from_numpy(exact))
        digests[name] = hashlib.sha256(stored.tobytes() + (b"" if scale is None else scale.tobytes())).hexdigest()
    return digests
