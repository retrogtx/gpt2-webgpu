# gpt2-webgpu

A from-scratch inference engine for GPT-2 small (124M parameters, 12 layers) in TypeScript and WebGPU. It loads the original trained weights and runs them on your own GPU in the browser. Every piece of math is a hand-written WGSL compute shader: no ONNX Runtime, transformers.js, or TensorFlow.js.

This is the **naive baseline** (stages 0 and 1): one GPU thread per matmul output element, fp32 everywhere, and no KV cache, so each new token reruns the whole sequence. Later stages (KV cache, tiled matmul, fp16/int8, speculative decoding) are measured against it and arrive as runtime switches next to it.

Everything runs locally. Nothing is deployed or uploaded.

## Setup

Needs Node 23.6+ (the scripts are TypeScript run directly by Node), pnpm, [uv](https://docs.astral.sh/uv/) for the Python reference, ffmpeg for `pnpm record`, and Google Chrome.

```sh
pnpm install
pnpm fetch-weights     # downloads GPT-2 small from Hugging Face into weights/gpt2 (548 MB, sha256 checked)
pnpm reference         # PyTorch reference dumps into reference/ (creates python/.venv on first run, ~800 MB)
```

`weights/` and `reference/` are gitignored. The Python side loads the same `weights/gpt2` folder, so the model is on disk once.

## Commands

| Command | What it does |
| --- | --- |
| `pnpm dev` | Serves the page at http://localhost:5173. Type a prompt, press Generate, watch text stream with a tokens/sec readout. |
| `pnpm compare` | Runs the engine in real Chrome on this machine's GPU and compares every saved tensor with PyTorch. Exits non-zero on a mismatch. |
| `pnpm bench` | Baseline tokens/sec in real Chrome. Results also go to `bench-results/`. |
| `pnpm record` | Records the page generating text to `renders/demo.mp4` and `renders/demo.png`. |
| `pnpm test` | Unit tests: safetensors parser, tokenizer against Python, sampler. |
| `pnpm inspect-weights` | Lists every tensor in the checkpoint using the project's own parser. |
| `pnpm typecheck` | `tsc --noEmit`. |

`compare`, `bench`, and `record` start the dev server and drive the installed Chrome through `playwright-core` (no browser download). `compare` and `bench` run headless by default; add `--headed` for a visible window. Each prints the WebGPU adapter and refuses to continue on a software fallback, so a number cannot silently come from a CPU rasterizer. On this Mac, headless Chrome reports `apple / metal-3`, the real GPU.

## Checking correctness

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

Greedy generation matches PyTorch for all 64 tokens. The smallest gap between the best and second-best logit along the way is 0.0136, about 45x the logit error, so no step was close to a tie.

### GPT-2 details, each checked against the real checkpoint

`python/dump_reference.py` asserts these on every run:

- **Conv1D weights are stored (in, out)**, the transpose of `nn.Linear`: `c_attn.weight` is 768x2304 and the layer computes `x @ W + b`. The engine uses them as stored.
- **`lm_head` is tied to `wte`**: the file has no `lm_head` tensor, the module shares storage with the embedding table, and it has no bias. The engine multiplies by `wte` in its stored (vocab, n_embd) layout.
- **The activation is `gelu_new`**, the tanh approximation. It differs from exact GELU by up to 4.7e-4, which is 6 to 14 times the tolerance at the first activation (7.9e-5 on the long prompt, 3.3e-5 on the short one).
- **Layernorm epsilon is 1e-5.**
- **Attention is causal**: the reference probabilities are exactly zero above the diagonal.
- **The file carries 12 `h.N.attn.bias` tensors that are not parameters**: 1024x1024 lower-triangular masks. 160 tensors in the file, 148 of them parameters (124,439,808 values). The engine skips the masks and masks by index.

One thing the checkpoint does not tell you: **WGSL `tanh` is wrong for large positive arguments on this backend.** Measured in Chrome 158 on Apple Metal, `tanh(43)` is 1, `tanh(44)` is 0, and from about 44.4 upward it is NaN; negative arguments are fine. GELU's inner term reaches the hundreds on real activations, and the first comparison run caught the NaN at `h.0.mlp.act`. The kernel clamps the argument to [-10, 10], which changes no fp32 result because `tanh(9.5)` is already exactly 1 there.

The tokenizer is the `gpt-tokenizer` library (r50k_base) for now. `pnpm test` checks it against ids produced by Python's `GPT2TokenizerFast` for 21 strings (both reference prompts, whitespace runs, newlines, accents, CJK, emoji, `<|endoftext|>`); the fixture is committed at `tests/fixtures/tokenizer.json`.

## How the engine is built

```
src/
  safetensors.ts            parser: 8-byte little-endian header length, JSON header, raw tensor bytes
  tokenizer.ts              GPT-2 BPE through gpt-tokenizer
  gpu/device.ts             adapter and device request, feature and limit report
  model/gpt2.ts             fetch the checkpoint, validate shapes, upload fp32 weights
  engine/
    kernels/*.wgsl          one compute shader per operation
    engine.ts               chains the kernels into a forward pass; runtime options live here
    generate.ts             token-by-token generation loop
    sample.ts               greedy, temperature, top-k (on the CPU, from the read-back logits)
  compare/                  reference loading and the per-tensor comparison
  pages/                    generate page, comparison page, benchmark page
python/dump_reference.py    the PyTorch reference
scripts/                    fetch-weights, inspect-weights, compare, bench, record
```

The kernels, each its own shader:

| Kernel | Computes | Invocations |
| --- | --- | --- |
| `embedding` | `wte[token] + wpe[position]` | one per output element |
| `layernorm` | mean, biased variance, scale and shift | one per row |
| `matmul_naive` | `x @ W + b` | one per output element, looping over the inner dimension |
| `attention_scores` | `q . k / sqrt(head_dim)`, masked above the diagonal | one per (head, query, key) |
| `softmax` | row softmax with the max subtracted | one per row |
| `attention_mix` | probability-weighted sum of value vectors | one per output element |
| `gelu` | tanh-approximation GELU | one per element |
| `add` | residual add | one per element |

A block is: `layernorm -> matmul (QKV) -> attention_scores -> softmax -> attention_mix -> matmul (output projection) -> add -> layernorm -> matmul -> gelu -> matmul -> add`. A forward pass is 147 dispatches encoded into one command buffer and submitted once; it resolves when the last position's logits have been read back.

Scratch buffers are allocated once at the model's 1024-token capacity and reused by every block and every pass. Only the sequence length inside each kernel's uniform params changes from token to token, so the per-token JavaScript cost is small and the baseline measures the kernels.

**Runtime switches** (`EngineOptions` in `src/engine/engine.ts`):

- `matmul: "naive"` picks the matmul kernel from the `MATMUL_KERNELS` table. A new kernel is a new WGSL file with the same bindings and one more entry.
- `logits: "all" | "last"`. `"all"` is the baseline: logits for every position, as a plain forward pass computes. `"last"` computes them for the final position only, the only row generation reads. It is here so that when the KV cache lands, the part of its speedup that comes merely from not computing unused logits can be told apart from the part that comes from caching.

`engine.setOptions()` switches at runtime; the page exposes `logits` as a dropdown.

## Baseline numbers

Conditions for every number below:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on battery with macOS Low Power Mode **on**. That is this Mac's battery setting. Low Power Mode caps performance, so numbers on AC power are probably higher; that has not been measured. `pnpm bench` prints the power state with every run.
- **Browser:** Chrome 158.0.8127.37, WebGPU adapter `apple / metal-3`, headless unless stated.
- **Workload:** prompt `Hello, I'm a language model,` (8 tokens), greedy decoding, fp32, naive matmul, no KV cache. The generated ids are checked against PyTorch's greedy output in the same run.
- **Timing:** wall-clock `performance.now()` around each token, from starting the forward pass to holding the sampled id after the logits were read back with `mapAsync`. A token is counted only when its GPU work has finished. Shader compilation is excluded by an untimed 2-token warm-up. `timestamp-query` is not used because Chrome quantizes it to 100 microseconds without developer flags.
- **Runs:** 3 per configuration; the table shows the median run and the range. The machine was not otherwise idle, and single runs were up to 2x slower than the median.

The raw per-token timings behind these tables are committed in `docs/baseline/`. They were recorded before `pnpm bench` started writing the power state into its output, so those files lack the `power` field; the state was read with `pmset` during the runs.

Tokens/sec over the first N generated tokens (`pnpm bench`):

| New tokens | Final sequence length | Baseline (`logits: all`) | Range | `logits: last` | Range |
| ---: | ---: | ---: | --- | ---: | --- |
| 16 | 24 | 30.4 | 30.1 to 30.9 | 35.1 | 33.8 to 38.2 |
| 64 | 72 | 16.4 | 11.3 to 17.3 | 24.9 | 24.2 to 24.9 |
| 128 | 136 | 9.06 | 7.58 to 9.17 | 14.6 | 14.6 to 16.5 |
| 256 | 264 | 5.49 | 4.89 to 5.56 | 8.79 | 8.23 to 9.46 |

Headed Chrome gives the same picture (baseline: 28.1, 16.8, 10.2, 5.67 tokens/sec at 16, 64, 128, 256).

The rate falls as the text grows because every token reruns the whole sequence: one token costs about 35 ms at sequence length 24, 108 ms at 72, 207 ms at 136, and 303 ms at 264. That growth is what the KV cache removes.

One run to the full context (`pnpm bench --tokens 1000 --runs 1`, same conditions, a single run so treat it as indicative): 2.07 tokens/sec over 512 tokens, 1.64 over 768, 1.40 over 1000, with one token costing about 1.3 s at sequence length 1008. No device loss or validation error at any length.

The page's own readout is a different workload from the benchmark (a 20-token prompt in the recorded demo, sampling with top-k, and Chrome capturing frames of the page at the same time during `pnpm record`), so it is not comparable to the table: recorded runs of 120 tokens measured between 6.6 and 9.3 tokens/sec.

## This GPU as WebGPU sees it

Chrome 158 on the M4 Pro, adapter `apple / metal-3` (Chrome hides the device name without developer flags):

| | Adapter supports | WebGPU default |
| --- | ---: | ---: |
| `maxBufferSize` | 4,294,967,292 | 268,435,456 |
| `maxStorageBufferBindingSize` | 4,294,967,292 | 134,217,728 |
| `maxComputeWorkgroupStorageSize` | 32,768 | 16,384 |
| `maxComputeInvocationsPerWorkgroup` | 1,024 | 256 |
| `maxComputeWorkgroupSizeX` / `Y` / `Z` | 1,024 / 1,024 / 64 | 256 / 256 / 64 |
| `maxComputeWorkgroupsPerDimension` | 65,535 | 65,535 |
| `maxStorageBuffersPerShaderStage` | 10 | 8 |
| `maxUniformBufferBindingSize` | 65,536 | 65,536 |

`shader-f16`, `timestamp-query`, and `subgroups` are all available. A device only gets a limit above the default if it asks for it: the engine requests the adapter's `maxBufferSize` and `maxStorageBufferBindingSize` because the token embedding table alone is 154 MB, over the 128 MB default binding limit. Everything else is still at its default.
