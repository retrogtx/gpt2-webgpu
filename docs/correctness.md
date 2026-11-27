# Checking correctness

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


`pnpm reference` runs Hugging Face GPT-2 in PyTorch on CPU in fp32 (one thread, so reruns are bit-identical) over two prompts and saves 123 tensors for each: the embedding sum, then for each of the 12 blocks the outputs of `ln_1`, the QKV projection, the attention probabilities, the attention output, the mid-block residual, `ln_2`, the MLP's first layer, the activation, the MLP output, and the block output, then `ln_f` and the logits. The short prompt is 8 tokens; the long one is 131 tokens (odd on purpose, with non-ASCII text) so indexing bugs that hide at short lengths or at multiples of the workgroup size show up. It also saves a 64-token greedy continuation. Each prompt is one safetensors file plus `reference/manifest.json`, read by the same parser that reads the weights.

`pnpm compare` runs the engine with tracing on, which copies every kernel's output off the GPU, and reports the max and mean absolute error per tensor in forward order, so the first diverging layer is the first failing row. Use `--all` for every tensor.

**Tolerance.** A tensor passes when

```
max abs err <= max(10 x fp32-vs-fp64 PyTorch gap at that tensor, 1e-6 x max(1, max |reference|))
```

The engine and PyTorch both work in fp32 but add products in different orders, so they legitimately differ by rounding, and by how much depends on the tensor: residual values near 3000 carry errors near 1e-3, attention probabilities near 1e-6. Rather than guess one number for all of them, the reference script reruns the model in fp64 and records how far fp32 PyTorch itself is from that at every tensor. Two correct fp32 implementations should sit within a small multiple of that from each other. Measured on this GPU, the engine is at most 3.8x that gap from PyTorch, so a factor of 10 leaves headroom while staying far below real bugs. `pnpm compare --inject eps` proves the last part: it runs with layernorm epsilon 1e-6 instead of 1e-5 and the comparison fails at the very first layernorm at 117x tolerance, even though the top-5 tokens and all 64 greedy tokens still match. The output-level checks alone would have missed it.

**Result on this machine** (Chrome 158, Apple M4 Pro, adapter `apple / metal-3`, PyTorch 2.15.0, transformers 5.24.1):

| | short (8 tokens) | long (131 tokens) |
| --- | --- | --- |
| Tensors within tolerance | 123 / 123 | 123 / 123 |
| Worst tensor, as a share of its tolerance | `h.1.attn.probs`, 27% | `h.5.mlp`, 38% |
| Logits: max abs err (max \|ref\|) | 1.1e-4 (180) | 3.1e-4 (318) |
| Final-position top-1 and top-5 | match | match |
| Argmax at every position | 8 / 8 | 131 / 131 |

The `logits: "last"` option is checked in the same run: its single row of logits is within tolerance of the reference's last row on both prompts (max abs err 1.1e-4).

The KV-cache path is checked against the same reference tensors with the same tolerance, two ways per prompt: the whole prompt as one prefill, and a short prefill (3 or 5 tokens) followed by every remaining token as its own one-token decode step, with each step's row stitched into place. All four pass with 123 / 123 tensors, and their worst cases are the same tensors at the same 27% and 38% as the full pass.

Every matmul kernel other than the naive one (`tiled`, `blocked`, `split`, `split-transposed`) goes through the same comparison with the same tolerance, selected for both many rows and one row: the full pass and the cached path (a short prefill, then one-token decode steps) on both prompts. All 16 passes have 123 / 123 tensors within tolerance. These kernels add their products in a different order from the naive one, which changes the rounding, but not for the worse: their worst tensor is at 32% of its tolerance, against 38% for the naive kernel. Greedy generation with the cache matches PyTorch for all 64 tokens with each of them.

The fast layernorm and attention kernels (`others: "fast"`) go through it twice: with the naive matmul, and with everything on (`blocked`, `split`, and the fast kernels). Since stage 3b every one of these configurations, the four matmul kernels included, is also run as a cached prefill of the whole prompt, so each has three passes per prompt: the full pass, the whole prompt as one cached prefill, and a short prefill followed by one-token decode steps. All 36 passes have 123 / 123 tensors within the same, unchanged tolerance. The fast kernels split each sum across invocations, which reorders it again; their worst tensor is `h.11.mlp.act` at 50% of its tolerance in one pass and under 38% in the others. Greedy generation with the cache matches PyTorch for all 64 tokens with the fast kernels, with and without the fast matmuls.

The quantized weight precisions (`fp16`, `int8`, `int8-mixed`, `int8-tensor`) are each compared with PyTorch running the same quantized weights, after checking by SHA-256 that the weights on the GPU are byte for byte the ones PyTorch used. All 24 passes have 123 / 123 tensors within tolerance; the details and the one adjustment to the rule are under stage 4.

Greedy generation matches PyTorch for all 64 tokens, with the cache off and with it on. Sampling with temperature 0.8, top-k 40, and a fixed seed produces the same 64 tokens with the cache off and on.

The smallest gap between the best and second-best logit along the way is 0.0136, about 45x the logit error, so no step was close to a tie.

## GPT-2 details, each checked against the real checkpoint

`python/dump_reference.py` asserts these on every run:

- **Conv1D weights are stored (in, out)**, the transpose of `nn.Linear`: `c_attn.weight` is 768x2304 and the layer computes `x @ W + b`. The engine uses them as stored.
- **`lm_head` is tied to `wte`**: the file has no `lm_head` tensor, the module shares storage with the embedding table, and it has no bias. The engine multiplies by `wte` in its stored (vocab, n_embd) layout.
- **The activation is `gelu_new`**, the tanh approximation. It differs from exact GELU by up to 4.7e-4, which is 6 to 14 times the tolerance at the first activation (7.9e-5 on the long prompt, 3.3e-5 on the short one).
- **Layernorm epsilon is 1e-5.**
- **Attention is causal**: the reference probabilities are exactly zero above the diagonal.
- **The file carries 12 `h.N.attn.bias` tensors that are not parameters**: 1024x1024 lower-triangular masks. 160 tensors in the file, 148 of them parameters (124,439,808 values). The engine skips the masks and masks by index.

One thing the checkpoint does not tell you: **WGSL `tanh` is wrong for large positive arguments on this backend.** Measured in Chrome 158 on Apple Metal, `tanh(43)` is 1, `tanh(44)` is 0, and from about 44.4 upward it is NaN; negative arguments are fine. GELU's inner term reaches the hundreds on real activations, and the first comparison run caught the NaN at `h.0.mlp.act`. The kernel clamps the argument to [-10, 10], which changes no fp32 result because `tanh(9.5)` is already exactly 1 there.

The tokenizer is the `gpt-tokenizer` library (r50k_base) for now. `pnpm test` checks it against ids produced by Python's `GPT2TokenizerFast` for 21 strings (both reference prompts, whitespace runs, newlines, accents, CJK, emoji, `<|endoftext|>`); the fixture is committed at `tests/fixtures/tokenizer.json`.

## Switching settings during generation

The demo page changes the engine's options between tokens. `pnpm compare` checks that this does not change what the engine computes, in two parts at the end of its run:

- **fp32, greedy, 64 tokens, nine switches at fixed positions.** Token 6: logits for the last position only. 12: KV cache on (one prefill over the text so far). 20: `blocked` matmul for many rows. 26: `split` matmul for one row. 32: fast layernorm and attention. 40: KV cache off. 46: KV cache on again. 52: back to the naive kernels. 58: the naive baseline. Result: **64 / 64 tokens match PyTorch's greedy output and 64 / 64 match the plain greedy run.**
- **Precision switched every 16 tokens** (fp32, int8, fp16, int8-mixed). Quantized weights legitimately produce different text, so each stretch is compared with a fresh engine at that precision started from the text before it. Result: **16 / 16 in each of the four stretches.**

A failure in either makes `pnpm compare` exit non-zero like any other mismatch.

## Speculative decoding

Speculative decoding ([stage 5](stage5.md)) must not change the output, so its checks are for equality, not for closeness within a tolerance. `pnpm compare` runs them after the switching checks, and each is a hard failure.

- **Rows.** A cached pass over several rows with `everyRow` against each of those rows in a one-token pass of its own, every logit compared with `===`: 9 rows after 60 cached positions, 17 after 100, 5 after 126 (the first and last cross a multiple of 64 positions, where a kernel that sliced by the pass's size would group its sums differently). Run with each of the five one-row matmul kernels and the fast layernorm and attention kernels, with the naive kernels throughout, with `blocked` / `split` and the naive others, and at fp16, int8, and int8-mixed. Result: **30 cases, 15,579,670 logits, none different.** With the `softmax_parallel` kernel as it was before stage 5, 16 of the 30 fail, with up to 91% of a case's logits different by at most 1.83e-4 (`docs/stage5/rows-with-old-softmax.txt`).
- **Greedy against PyTorch, drafting off and on.** The 64-token reference and two 96-token references written by `python/dump_speculative.py` (a week's weather as a list, and getters and setters), chosen so that the continuation copies some spans of the prompt and departs from others. With the fast kernels and with the naive ones. Result: **64 / 64 and 96 / 96 against PyTorch with drafting off and with it on,** with 46 of 48, 31 of 66, and 59 of 89 draft tokens accepted and 1, 14, and 8 rejections, each a cache rollback followed by tokens that also match. The smallest gap between PyTorch's top two logits on the new references is 0.078.
- **Seeded sampling, drafting off against on.** Temperature 0.8, top-k 40, seed 1, 160 tokens, both new prompts, at fp32, fp16, int8, and int8-mixed. Result: **160 / 160 in all eight runs,** with 15 to 23 rejections in each.
- **Past the end of the context.** 2,200 sampled tokens from the code prompt with the context sliding to 256 tokens twice. Result: **2,200 / 2,200 identical.** The loop as first written, which let a draft use the last position of the context, gives 1,278 / 2,200.

The section fails unless some run had drafts both accepted and rejected and went on after a rollback, so it cannot pass by never drafting. `pnpm bench --mode speculate` makes the same on-against-off comparison on every run it times, and also checks that each run's passes are the ones `replay` computes from its tokens.
