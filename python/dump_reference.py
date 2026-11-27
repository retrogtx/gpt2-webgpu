"""Reference activations for the WebGPU engine.

Runs Hugging Face GPT-2 small on CPU in fp32 and saves the output of every layer for
two fixed prompts, plus a greedy continuation, so the TypeScript engine can be checked
tensor by tensor. Each prompt becomes one safetensors file; reference/manifest.json
lists the tensors in forward order and carries everything that is not a tensor.

Run from the repo root with: pnpm reference

With --precision fp16, int8, int8-tensor, or int8-mixed the weights of both models are quantized first
(python/quantize.py) and the dump goes to reference/<precision>/. The engine in that
precision is then checked against PyTorch running the same quantized weights, with the
same tolerance, so a kernel bug cannot hide inside quantization error.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import quantize

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "gpt2"
OUT = ROOT / "reference"
TOKENIZER_FIXTURE = ROOT / "tests" / "fixtures" / "tokenizer.json"

GREEDY_NEW_TOKENS = 64

PROMPTS = {
    # The fixed prompt: per-layer comparison and the greedy continuation both use it.
    "short": "Hello, I'm a language model,",
    # Long enough, and of an odd token count, that indexing bugs which hide at short
    # lengths or at multiples of the workgroup size show up.
    "long": (
        "In 1936, Alan Turing published “On Computable Numbers”, a paper that introduced an abstract "
        "machine able to carry out any calculation that can be written as a step-by-step procedure. "
        "The idea was simple: a tape, a head that reads and writes symbols, and a finite table of rules.\n\n"
        "Nearly ninety years later, the same principle runs inside every laptop & phone — only about "
        "10^12 times faster. A café in Zürich can serve a résumé-reading model for €0.02 per request 🙂, "
        "and the arithmetic underneath is still additions and multiplications, repeated billions of "
        "times per second."
    ),
}

# Extra strings that only exercise the tokenizer.
TOKENIZER_CASES = [
    "",
    " ",
    "Hello world",
    " Hello world",
    "Hello  world   with   runs of spaces",
    "Trailing space ",
    "line one\nline two\n\nline four\r\nwindows",
    "\ttabs\tand\ttabs",
    "It's can't won't I'd they're we've",
    "3.14159 2,718,281 0x1F 1e-5 100%",
    "naïve café résumé Zürich jalapeño",
    "日本語のテキスト и немного русского",
    "emoji 🙂🚀 👩‍💻 flags 🇮🇳",
    "<|endoftext|>",
    "before<|endoftext|>after",
    "function add(a, b) { return a + b; } // code",
    "https://example.com/path?query=1&other=two#frag",
    "SHOUTING and whispering and MiXeD",
    "antidisestablishmentarianism supercalifragilisticexpialidocious",
]


def capture(model, ids):
    """One forward pass; returns {name: tensor} in forward order, batch dimension removed."""
    out = {}
    hooks = []

    def save(name, pick=lambda o: o):
        return lambda module, args, output: out.__setitem__(name, pick(output)[0].detach())

    def save_attn(i):
        def hook(module, args, output):
            out[f"h.{i}.attn.probs"] = output[1][0].detach()
            out[f"h.{i}.attn"] = output[0][0].detach()

        return hook

    def save_input(name):
        return lambda module, args: out.__setitem__(name, args[0][0].detach())

    t = model.transformer
    hooks.append(t.drop.register_forward_hook(save("emb")))
    for i, block in enumerate(t.h):
        hooks.append(block.ln_1.register_forward_hook(save(f"h.{i}.ln_1")))
        hooks.append(block.attn.c_attn.register_forward_hook(save(f"h.{i}.attn.c_attn")))
        hooks.append(block.attn.register_forward_hook(save_attn(i)))
        hooks.append(block.ln_2.register_forward_pre_hook(save_input(f"h.{i}.resid_mid")))
        hooks.append(block.ln_2.register_forward_hook(save(f"h.{i}.ln_2")))
        hooks.append(block.mlp.c_fc.register_forward_hook(save(f"h.{i}.mlp.c_fc")))
        hooks.append(block.mlp.act.register_forward_hook(save(f"h.{i}.mlp.act")))
        hooks.append(block.mlp.register_forward_hook(save(f"h.{i}.mlp")))
        hooks.append(block.register_forward_hook(save(f"h.{i}", lambda o: o if isinstance(o, torch.Tensor) else o[0])))
    hooks.append(t.ln_f.register_forward_hook(save("ln_f")))
    with torch.no_grad():
        out_logits = model(torch.tensor([ids])).logits[0]
    for h in hooks:
        h.remove()
    out["logits"] = out_logits
    return out


def greedy(model, ids, n):
    """Argmax decoding with no cache: every step reruns the whole sequence, like the naive engine."""
    ids = list(ids)
    new, margins = [], []
    with torch.no_grad():
        for _ in range(n):
            last = model(torch.tensor([ids])).logits[0, -1]
            top = torch.topk(last, 2)
            new.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            ids.append(new[-1])
    return new, margins


def verify_traps(model, tok):
    """The GPT-2 facts the engine relies on, asserted against the real checkpoint."""
    cfg = model.config
    checks = {}
    with safe_open(WEIGHTS / "model.safetensors", framework="np") as f:
        keys = set(f.keys())
        file_c_attn = f.get_tensor("h.0.attn.c_attn.weight")
    params = {n for n, _ in model.named_parameters()}

    # Conv1D stores (in, out), the transpose of nn.Linear's (out, in), and computes x @ W + b.
    block = model.transformer.h[0]
    assert tuple(block.attn.c_attn.weight.shape) == (768, 2304) and file_c_attn.shape == (768, 2304)
    assert tuple(block.mlp.c_fc.weight.shape) == (768, 3072) and tuple(block.mlp.c_proj.weight.shape) == (3072, 768)
    x = torch.randn(3, 768, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.allclose(block.attn.c_attn(x), x @ block.attn.c_attn.weight + block.attn.c_attn.bias, atol=1e-5)
    checks["conv1d_weight_is_in_by_out"] = True

    # lm_head has no tensor of its own in the file and shares storage with wte; it has no bias.
    assert not any(k.startswith("lm_head") for k in keys)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    assert model.lm_head.bias is None
    checks["lm_head_tied_to_wte_no_bias"] = True

    # gelu_new is the tanh approximation.
    assert cfg.activation_function == "gelu_new"
    v = torch.linspace(-6, 6, 241)
    tanh_gelu = 0.5 * v * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3)))
    assert torch.allclose(block.mlp.act(v), tanh_gelu, atol=1e-7)
    checks["activation_is_tanh_gelu"] = True
    checks["tanh_gelu_vs_exact_gelu_max_abs_diff"] = float((tanh_gelu - torch.nn.functional.gelu(v)).abs().max())

    assert cfg.layer_norm_epsilon == 1e-5 and all(m.eps == 1e-5 for m in model.modules() if isinstance(m, torch.nn.LayerNorm))
    checks["layernorm_eps"] = 1e-5

    # The file carries one 1024x1024 lower-triangular mask per block that is not a parameter.
    mask_keys = sorted(k for k in keys if k.endswith(".attn.bias"))
    assert len(mask_keys) == 12 and not any(k in params or f"transformer.{k}" in params for k in mask_keys)
    with safe_open(WEIGHTS / "model.safetensors", framework="np") as f:
        mask = f.get_tensor("h.0.attn.bias")
    assert mask.shape == (1, 1, 1024, 1024) and np.array_equal(mask[0, 0], np.tril(np.ones((1024, 1024), dtype=mask.dtype)))
    checks["file_has_non_parameter_attn_bias_masks"] = len(mask_keys)
    checks["file_tensor_count"] = len(keys)
    checks["parameter_count"] = sum(p.numel() for p in model.parameters())

    assert (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.n_positions, cfg.vocab_size) == (12, 12, 768, 1024, 50257)
    assert tok.eos_token_id == 50256
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("fp32",) + quantize.PRECISIONS, default="fp32")
    precision = parser.parse_args().precision
    out_dir = OUT if precision == "fp32" else OUT / precision
    torch.manual_seed(0)
    torch.set_num_threads(1)  # one thread fixes the summation order, so reruns are bit-identical
    tok = GPT2TokenizerFast.from_pretrained(WEIGHTS, local_files_only=True)
    # Eager attention returns the attention probabilities; the default SDPA path does not.
    model = GPT2LMHeadModel.from_pretrained(WEIGHTS, local_files_only=True, attn_implementation="eager")
    model = model.to("cpu", torch.float32).eval()
    model64 = copy.deepcopy(model).double()

    checks = verify_traps(model, tok)
    out_dir.mkdir(parents=True, exist_ok=True)
    digests = {} if precision == "fp32" else quantize.apply(model, model64, precision)
    manifest = {
        "precision": precision,
        # SHA-256 of each quantized weight tensor as stored (and its scales), for the engine to match.
        "quantized_sha256": digests,
        "model": "openai-community/gpt2",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "float32",
        "checks": checks,
        "prompts": [],
    }

    for name, text in PROMPTS.items():
        ids = tok(text)["input_ids"]
        acts = capture(model, ids)
        acts64 = capture(model64, ids)
        # Attention is causal: no position attends to a later one.
        for i in range(12):
            assert float(torch.triu(acts[f"h.{i}.attn.probs"], diagonal=1).abs().max()) == 0.0
        tensors = []
        for key, value in acts.items():
            diff = (value.double() - acts64[key]).abs()
            tensors.append(
                {
                    "name": key,
                    "shape": list(value.shape),
                    "max_abs": float(value.abs().max()),
                    # How far fp32 PyTorch is from an fp64 run of the same weights: the size of
                    # error that float rounding alone produces at this tensor.
                    "fp64_max_abs_err": float(diff.max()),
                    "fp64_mean_abs_err": float(diff.mean()),
                }
            )
        save_file({k: np.ascontiguousarray(v.numpy()) for k, v in acts.items()}, out_dir / f"{name}.safetensors")
        logits = acts["logits"]
        top5 = torch.topk(logits[-1], 5)
        manifest["prompts"].append(
            {
                "name": name,
                "text": text,
                "token_ids": ids,
                "file": f"{name}.safetensors",
                "tensors": tensors,
                "argmax_per_position": logits.argmax(dim=-1).tolist(),
                "top5_ids": top5.indices.tolist(),
                "top5_logits": top5.values.tolist(),
                "top5_tokens": [tok.decode([i]) for i in top5.indices.tolist()],
            }
        )
        worst = max(tensors, key=lambda t: t["fp64_max_abs_err"])
        print(f"{name}: {len(ids)} tokens, {len(tensors)} tensors, top5 {manifest['prompts'][-1]['top5_tokens']}")
        print(f"  fp32 vs fp64: worst max abs err {worst['fp64_max_abs_err']:.3e} at {worst['name']} (max |x| {worst['max_abs']:.1f})")

    prompt_ids = manifest["prompts"][0]["token_ids"]
    new, margins = greedy(model, prompt_ids, GREEDY_NEW_TOKENS)
    new64, _ = greedy(model64, prompt_ids, GREEDY_NEW_TOKENS)
    manifest["greedy"] = {
        "prompt": "short",
        "new_token_ids": new,
        # Gap between the best and second-best logit at each step; a small gap marks a step
        # where float rounding could legitimately pick the other token.
        "top1_minus_top2": margins,
        "fp64_new_token_ids": new64,
        "text": tok.decode(new),
    }
    print(f"greedy: {GREEDY_NEW_TOKENS} tokens, smallest top1-top2 gap {min(margins):.4f}, fp64 agrees: {new == new64}")
    print("  " + repr(PROMPTS["short"] + tok.decode(new)))

    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    if precision != "fp32":
        print(f"wrote {out_dir}/ ({precision} weights)")
        return

    cases = list(PROMPTS.values()) + TOKENIZER_CASES
    TOKENIZER_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    TOKENIZER_FIXTURE.write_text(
        json.dumps(
            {
                "source": f"GPT2TokenizerFast, transformers {transformers.__version__}",
                "cases": [{"text": c, "ids": tok(c)["input_ids"]} for c in cases],
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(f"checks: {json.dumps(checks)}")
    print(f"wrote {OUT}/ and {TOKENIZER_FIXTURE}")


if __name__ == "__main__":
    main()
