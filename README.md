# gpt2-webgpu

A from-scratch inference engine for GPT-2 small (124M parameters, 12 layers) in TypeScript and WebGPU. It loads the original trained weights and runs them on your own GPU in the browser. Every piece of math is a hand-written WGSL compute shader: no ONNX Runtime, transformers.js, or TensorFlow.js.

The starting point is a deliberately **naive baseline** (stages 0 and 1): one GPU thread per matmul output element, fp32 everywhere, and no KV cache, so each new token reruns the whole sequence. Every optimization is a runtime switch beside that baseline, so before and after are always measurable in the same build. So far there is one: the **KV cache** (stage 2). Tiled matmul, fp16/int8, and speculative decoding come later.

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
| `pnpm bench` | Tokens/sec in real Chrome, prefill and decode reported separately. `--config baseline`, `last`, or `kv-cache`; `--mode prefill` and `--mode breakdown` for the other two measurements. Results also go to `bench-results/`. |
| `pnpm chart` | Redraws `docs/stage2/kv-cache.svg` and `.png` from the runs saved in `docs/stage2/`. |
| `pnpm record` | Records the page generating the same prompt with the KV cache off and then on, to `renders/demo.mp4` and `renders/demo.png`. |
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

The KV-cache path is checked against the same reference tensors with the same tolerance, two ways per prompt: the whole prompt as one prefill, and a short prefill (3 or 5 tokens) followed by every remaining token as its own one-token decode step, with each step's row stitched into place. All four pass with 123 / 123 tensors, and their worst cases are the same tensors at the same 27% and 38% as the full pass.

Greedy generation matches PyTorch for all 64 tokens, with the cache off and with it on. Sampling with temperature 0.8, top-k 40, and a fixed seed produces the same 64 tokens with the cache off and on.

The smallest gap between the best and second-best logit along the way is 0.0136, about 45x the logit error, so no step was close to a tie.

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
| `kv_append` | copies the new rows' keys and values into a layer's cache | one per element |
| `attention_scores_cached` | new rows' queries against every cached key | one per (head, new row, position) |
| `attention_mix_cached` | probability-weighted sum of cached value vectors | one per output element |

A block is: `layernorm -> matmul (QKV) -> attention_scores -> softmax -> attention_mix -> matmul (output projection) -> add -> layernorm -> matmul -> gelu -> matmul -> add`. A forward pass is 147 dispatches encoded into one command buffer and submitted once; it resolves when the last position's logits have been read back.

Scratch buffers are allocated once at the model's 1024-token capacity and reused by every block and every pass. Only the sequence length inside each kernel's uniform params changes from token to token, so the per-token JavaScript cost is small and the baseline measures the kernels.

**The KV cache** is a second plan over the same kernels. Each layer gets a cache buffer with one row per position holding that position's key and value. `engine.extend(newTokens)` runs only the new rows: it projects them to Q, K, V, appends their K and V to the cache, and attends from the new rows' queries over everything cached. The first call after `engine.reset()` is the prefill over the whole prompt; each later call passes one token. Everything outside attention (layernorm, the four matmuls, GELU, the residual adds, the output head) is the same kernel as in the full pass, run on one row instead of all of them. The full pass, `engine.forward(tokens)`, is unchanged and still the default.

**Runtime switches** (`EngineOptions` in `src/engine/engine.ts`):

- `matmul: "naive"` picks the matmul kernel from the `MATMUL_KERNELS` table. A new kernel is a new WGSL file with the same bindings and one more entry.
- `logits: "all" | "last"`. `"all"` is the baseline: logits for every position, as a plain forward pass computes. `"last"` computes them for the final position only, the only row generation reads. It is here so that when the KV cache lands, the part of its speedup that comes merely from not computing unused logits can be told apart from the part that comes from caching.

- `kvCache: false | true`. Off, generation calls `forward` on the whole sequence for every token. On, it calls `extend` as described above.

`engine.setOptions()` switches at runtime; the page exposes `logits` as a dropdown and `kvCache` as a checkbox, and lists each finished run with its settings and speed so two runs can be compared side by side.

## Stage 2: what the KV cache changes

![Tokens per second and milliseconds per token against sequence length for the baseline, last-position logits, and the KV cache](docs/stage2/kv-cache.png)

Without the cache the cost of a token grows with the sequence, because every token reruns all of it. With the cache a token costs nearly the same at length 1000 as at length 20.

Conditions for every number in this section, unless a line says otherwise:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on AC power, Low Power Mode off, read with `pmset` before and after each run. All three configurations were measured in one session, 2026-11-27.
- **Browser:** Chrome 158.0.8127.37 headless, WebGPU adapter `apple / metal-3`.
- **Workload:** prompt `Hello, I'm a language model,` (8 tokens), greedy, fp32, naive matmul. Generated ids are checked against PyTorch's greedy output in the same run.
- **Timing:** wall-clock `performance.now()` around each token, from starting its pass to holding the sampled id after the logits readback (`mapAsync`). Shader compilation is excluded by an untimed warm-up.
- **Prefill and decode are separate.** Prefill is the first token, whose pass processes the whole prompt. Decode is every token after it.

The three configurations: **baseline** (no cache, logits for every position), **last** (no cache, logits for the last position only), and **KV cache** (which also computes only the last position's logits).

### Decode speed

Decode tokens/sec over the first N new tokens; 3 runs each, median with the range in brackets (`pnpm bench --config <name>`):

| New tokens | Final sequence length | Baseline | Last | KV cache |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 24 | 27.8 (25.2 to 32.7) | 38.3 (37.6 to 38.4) | 40.6 (40.5 to 41.5) |
| 64 | 72 | 16.7 (13.1 to 21.9) | 28.9 (28.0 to 29.0) | 41.1 (40.1 to 41.2) |
| 128 | 136 | 9.45 (9.23 to 13.4) | 19.8 (19.1 to 19.9) | 40.3 (40.0 to 40.8) |
| 256 | 264 | 5.97 (5.24 to 6.86) | 11.8 (11.7 to 12.2) | 39.7 (39.4 to 39.8) |

To the full context, 1000 new tokens (`--tokens 1000`; KV cache 3 runs, baseline and last 1 run each, so those two are indicative):

| New tokens | Final sequence length | Baseline | Last | KV cache |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 520 | 3.84 | 6.21 | 38.2 (37.6 to 38.3) |
| 768 | 776 | 2.38 | 3.87 | 36.9 (36.3 to 37.1) |
| 1000 | 1008 | 1.81 | 2.71 | 35.8 (35.0 to 36.0) |

The cost of one token at a given sequence length (median of the 8 tokens before it):

| Sequence length | Baseline | Last | KV cache | Cache vs last | Cache vs baseline |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 37.2 ms | 27.4 ms | 24.2 ms | 1.1x | 1.5x |
| 264 | 295 ms | 155 ms | 25.7 ms | 6.0x | 11.5x |
| 1008 | 1136 ms | 879 ms | 32.3 ms | 27x | 35x |

The cache's own gain is the "cache vs last" column. The rest of the gap to the baseline comes from not computing logits nobody reads. At short lengths the cache gains almost nothing, because a pass of any size costs about 24 ms here; the breakdown below shows why.

The baseline's line in the chart is a single run, and its jumps between sequence lengths 570 and 900 are other activity on the machine, not the engine.

### Prefill

One pass over a prompt, ending when the last position's logits are read back; 5 repetitions, median (`pnpm bench --mode prefill`). The prompt is the benchmark sentence repeated to the given length.

| Prompt tokens | Baseline | Last | KV cache | KV cache, prompt tokens/sec |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 25.9 ms | 29.5 ms | 29.7 ms | 269 |
| 32 | 39.1 ms | 36.1 ms | 36.2 ms | 884 |
| 128 | 111 ms | 92.7 ms | 92.8 ms | 1,379 |
| 256 | 267 ms | 183 ms | 182 ms | 1,410 |
| 512 | 614 ms | 399 ms | 389 ms | 1,316 |
| 1000 | 1,151 ms | 820 ms | 728 ms | 1,374 |

A cached prefill costs the same as an uncached last-position pass, as it should: it is the same work plus copying keys and values into the cache. On the 8-token benchmark prompt, time to first token in the generation runs was 24.0 ms with the cache, 24.2 ms for last, and 32.0 ms for the baseline.

Prefill and decode behave very differently. A 256-token prefill processes 1,410 tokens/sec, about 0.7 ms per token, while a cached decode step takes about 25 ms for one token. The same kernels are 35 times more efficient per token when they have many rows to work on.

### Where a cached token's time goes

`pnpm bench --mode breakdown` measures ordinary cached decode steps at several cache lengths, the same step with every dispatch emptied (uniform writes, encoding, submission, 159 empty passes, and the readback, with no kernel work), and the GPU time of every kernel with timestamp queries. For that last part Chrome is started with `--enable-webgpu-developer-features`, which stops it rounding timestamps to 100 microseconds. Medians of 24 ordinary steps, 24 emptied steps, and 8 profiled steps per column; milliseconds unless stated.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode step, wall-clock** | **24.7** | **25.4** | **27.1** | **29.1** | **32.0** |
| Tokens/sec | 40.5 | 39.4 | 36.9 | 34.4 | 31.3 |
| JavaScript: uniform writes, encode, submit | 0.2 | 0.2 | 0.3 | 0.3 | 0.3 |
| Same step with every dispatch emptied | 1.1 | 1.0 | 1.0 | 1.2 | 0.8 |
| GPU, first kernel start to last kernel end | 24.3 | 24.9 | 26.6 | 28.2 | 32.1 |
| GPU, sum of the kernels' own time | 23.7 | 24.2 | 25.9 | 27.4 | 31.3 |
| MLP matmul 2, 3072 to 768 (12 dispatches) | 10.35 | 10.30 | 10.42 | 10.19 | 10.21 |
| Layernorm (25) | 3.77 | 3.77 | 3.81 | 3.76 | 3.76 |
| QKV projection matmul, 768 to 2304 (12) | 2.76 | 2.74 | 2.77 | 2.62 | 2.70 |
| MLP matmul 1, 768 to 3072 (12) | 2.69 | 2.69 | 2.70 | 2.77 | 2.71 |
| Attention output matmul, 768 to 768 (12) | 2.63 | 2.62 | 2.66 | 2.63 | 2.62 |
| Output head matmul, 768 to 50257 (1) | 0.83 | 0.84 | 0.84 | 0.82 | 0.82 |
| Attention softmax (12) | 0.19 | 0.56 | 1.25 | 2.44 | 4.59 |
| Attention mix over cached values (12) | 0.20 | 0.48 | 1.00 | 1.80 | 3.48 |
| Attention scores over cached keys (12) | 0.11 | 0.11 | 0.13 | 0.19 | 0.30 |
| Residual add, GELU, cache append, embedding (49) | 0.16 | 0.17 | 0.17 | 0.17 | 0.16 |

A logits readback with no kernels at all takes 0.2 ms, and an empty submit takes 0.1 ms.

What this says:

- **The limit is kernel time, not overhead.** Of a 24.7 ms step, 23.7 ms is the kernels themselves. Everything else (159 uniform writes, encoding, submission, the passes' fixed cost, the readback) is about 1 ms, 4% of the step.
- **Four matmuls per block are 75% of the step** (18.4 of 24.7 ms), and the second MLP matmul alone is 42%.
- **A matmul's time follows the length of its inner loop, not how much it reads.** The three matmuls with a 768-long inner loop take about 0.22 ms per dispatch whether they produce 768, 2304, or 3072 outputs. The one with a 3072-long inner loop takes 0.86 ms, four times as long. That is about 0.28 microseconds per inner-loop step. With one row there are only 768 to 3072 invocations, each walking its whole column of the weight matrix one element at a time with a stride of a full row, so the dispatch takes as long as one invocation's serial loop and most of the GPU has nothing to do. Whether the stride or the small invocation count matters more was not separated here.
- **The output head is the counter-example.** It reads 154 MB, 31% of all the weight bytes, in 0.83 ms, because it has 50,257 invocations each reading a contiguous row.
- **Layernorm is 15% of the step** for the same reason in its purest form: one invocation normalizes a whole row with three serial loops, about 0.15 ms each time, 25 times per token.
- **The cached rate is not perfectly flat, and attention is what grows.** From 16 to 980 cached positions a step gains 7.3 ms. Softmax (+4.4 ms), the mix over cached values (+3.3 ms), and the scores (+0.2 ms) account for all of it: softmax is one invocation per head walking every cached position, and the mix is one invocation per output element doing the same. Everything else is constant.

### Achieved memory bandwidth

One cached decode step reads 494.6 MB of weights: every block's parameters once, the whole embedding table once for the output head, the final layernorm, and one row of position embeddings. It also reads the cached keys and values, 73.7 kB per cached position.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weights: MB per token x tokens/sec | 20.0 GB/s | 19.5 | 18.3 | 17.0 | 15.5 |
| Weights plus cached keys and values | 20.1 GB/s | 19.8 | 18.9 | 18.3 | 17.7 |

About 20 GB/s is roughly 7% of the 273 GB/s Apple quotes for the M4 Pro's memory (that figure has not been verified in this project). The kernels differ widely: the output head moves its 154 MB at about 186 GB/s, while the second MLP matmul moves 113 MB at about 11 GB/s. So cached decode is far from bandwidth-bound; it is held back by the shape of the naive matmul when there is only one row.

### On battery in Low Power Mode

The Mac went back to battery partway through the session, so these were measured there, for the record. Same workload, 1000 new tokens, 3 runs each:

| | Decode tok/s over 16 | over 256 | over 1000 |
| --- | ---: | ---: | ---: |
| Last (no cache) | 32.9 | 7.82 | 2.05 |
| KV cache | 38.5 | 37.5 | 34.1 |

Low Power Mode costs the uncached path about a quarter to a third of its speed (2.05 against 2.71 tokens/sec over 1000 tokens on AC) and the cached path almost nothing (34.1 against 35.8): a cached step's kernel time is the same 23 ms in both power states. The raw runs are in `docs/stage2/low-power/`.

All raw per-token timings and profiles for this section are committed in `docs/stage2/`.

## Stage 1 baseline numbers (on battery)

These were measured before the Mac was on AC power, and are kept for the record. For comparisons, use the stage 2 tables above, where all configurations share one session and power state. `pnpm bench --logits last` from that time is now `pnpm bench --config last`.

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
