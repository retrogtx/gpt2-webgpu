"""Which int8 scale costs what: a PyTorch-only experiment behind the README's stage 4 notes.

Quantizes GPT-2 small's matmul weights to int8 with the scale taken along different axes,
for the block matrices and the embedding table separately, and measures perplexity and
top-1 agreement with fp32 over the passages of dump_quality.py. Only "int8" (per output
row everywhere), "int8-tensor", and "int8-mixed" exist in the engine; the rest are here to
show where int8's loss comes from. The last two rows untie the table's two uses.

Run with: cd python && uv run int8_scale_choices.py
"""

import copy

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import dump_quality as dq
import quantize


def int8(w, axis):
    """w quantized to int8 with one scale per slice along axis (None: one for the matrix), as fp32 values."""
    peak = np.abs(w).max(axis=axis, keepdims=True) if axis is not None else np.abs(w).max()
    scale = np.where(peak == 0, 1, peak / 127).astype(np.float32)
    return (np.clip(np.rint(w / scale), -127, 127) * scale).astype(np.float32)


def fp16(w):
    return w.astype(np.float16).astype(np.float32)


# Each rule maps (name, weights, the axis along which one output's weights run) to the values to use.
RULES = {
    "fp32": lambda name, w, axis: w,
    "int8: per output row, every matrix": lambda name, w, axis: int8(w, axis),
    "int8-tensor: one scale per matrix": lambda name, w, axis: int8(w, None),
    "blocks int8 per output row, table fp32": lambda name, w, axis: w if name == "wte.weight" else int8(w, axis),
    "blocks fp32, table int8 per token row": lambda name, w, axis: int8(w, axis) if name == "wte.weight" else w,
    "int8-mixed: blocks int8 per output row, table fp16": lambda name, w, axis: fp16(w) if name == "wte.weight" else int8(w, axis),
    "blocks int8 per output row, table int8 per column": lambda name, w, axis: int8(w, 1 - axis if name == "wte.weight" else axis),
    "blocks int8 per input row, table int8 per token row": lambda name, w, axis: int8(w, axis if name == "wte.weight" else 1 - axis),
}


def main():
    torch.set_num_threads(4)
    tok = GPT2TokenizerFast.from_pretrained(dq.WEIGHTS, local_files_only=True)
    base = GPT2LMHeadModel.from_pretrained(dq.WEIGHTS, local_files_only=True).eval()
    passages = [np.array(tok(text)["input_ids"]) for text in dq.PASSAGES.values()]
    positions = sum(len(ids) - 1 for ids in passages)
    models = []
    for label, rule in RULES.items():
        model = copy.deepcopy(base)
        for name, param, axis in quantize.matrices(model):
            with torch.no_grad():
                param.copy_(torch.from_numpy(rule(name, param.detach().numpy().copy(), axis)))
        models.append((label, model))
    # The table is used twice, as the embedding and as the output head. Untied, each use can be quantized alone.
    table = base.transformer.wte.weight.detach().numpy().copy()
    for label, in_embedding, in_head in [("only the embedding reads an int8 table (blocks fp32)", True, False), ("only the output head reads an int8 table (blocks fp32)", False, True)]:
        model = copy.deepcopy(base)
        model.transformer.wte.weight = torch.nn.Parameter(torch.from_numpy(int8(table, 1) if in_embedding else table))
        model.lm_head.weight = torch.nn.Parameter(torch.from_numpy(int8(table, 1) if in_head else table))
        models.append((label, model))

    reference = None
    for label, model in models:
        nll, top = [], []
        for ids in passages:
            best, losses = dq.measure(dq.run(model, ids.tolist()), ids)
            nll.append(losses)
            top.append(best[:-1])
        top = np.concatenate(top)
        reference = top if reference is None else reference
        agree = int((top == reference).sum())
        print(f"{label:52s} perplexity {np.exp(np.concatenate(nll).mean()):8.4f}  top-1 agreement with fp32 {agree}/{positions} ({100 * agree / positions:.2f}%)")


if __name__ == "__main__":
    main()
