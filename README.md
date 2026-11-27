# gpt2-webgpu

A from-scratch inference engine for GPT-2 small (124M parameters, 12 layers) in TypeScript and WebGPU. It loads the original trained weights and runs them on your own GPU in the browser. Every piece of math is a hand-written WGSL compute shader: no ONNX Runtime, transformers.js, or TensorFlow.js.

The starting point is a deliberately **naive baseline** (stages 0 and 1): one GPU thread per matmul output element, fp32 everywhere, and no KV cache, so each new token reruns the whole sequence. Every optimization is a runtime switch beside that baseline, so before and after are always measurable in the same build. So far there are four: the **KV cache** (stage 2), **faster matmul kernels**, one for prefill and one for decode (stage 3), **layernorm and attention kernels that share each row** instead of walking it in one GPU thread (stage 3b), and **weights stored as fp16 or int8** (stage 4). With the first three, a cached token takes 3.6 ms instead of 23 ms (280 tokens/sec instead of 43 at short lengths, and 259 averaged over 1000 tokens, where the naive kernels gave 35) and a 1000-token prompt is processed in 91 ms instead of 553 ms. fp16 weights halve the model on the GPU and bring decode to 366 tokens/sec with the same output at 99.8% of positions; int8 quarters it and reaches 397 tokens/sec, at a cost in accuracy that stage 4 measures. Speculative decoding comes later.

Everything runs locally. Nothing is deployed or uploaded.

## Setup

Needs Node 23.6+ (the scripts are TypeScript run directly by Node), pnpm, [uv](https://docs.astral.sh/uv/) for the Python reference, ffmpeg for `pnpm record`, and Google Chrome.

```sh
pnpm install
pnpm fetch-weights     # downloads GPT-2 small from Hugging Face into weights/gpt2 (548 MB, sha256 checked)
pnpm reference         # PyTorch reference dumps into reference/ (814 MB: fp32, four quantized sets, quality logits; creates python/.venv on first run, ~800 MB)
```

`weights/` and `reference/` are gitignored. The Python side loads the same `weights/gpt2` folder, so the model is on disk once.

## Commands

| Command | What it does |
| --- | --- |
| `pnpm dev` | Serves the page at http://localhost:5173. Type a prompt, press Generate, watch text stream with a tokens/sec readout. |
| `pnpm compare` | Runs the engine in real Chrome on this machine's GPU and compares every saved tensor with PyTorch, at fp32 and, for each quantized precision, with PyTorch running the same quantized weights. Exits non-zero on a mismatch. |
| `pnpm bench` | Tokens/sec in real Chrome, prefill and decode reported separately. `--config baseline`, `last`, or `kv-cache`, with `--matmul` and `--matvec` naming the matmul kernels for many rows and for one row, `--others fast` for the fast layernorm and attention kernels, and `--precision fp16`, `int8`, `int8-mixed`, or `int8-tensor` for how the weights are stored. `--mode prefill`, `--mode breakdown`, `--mode quality` (memory and output quality at every precision), `--mode kernels` (each matmul kernel alone), and `--mode roofline` (read bandwidth) for the other measurements. Results also go to `bench-results/`. |
| `pnpm chart` | Redraws `docs/stage2/kv-cache`, `docs/stage3/kernels`, `docs/stage3b/others`, and `docs/stage4/precision` (`.svg` and `.png`) from the runs saved beside them. |
| `pnpm record` | Records the page generating from a long prompt three times with the same seed and everything on, the weights stored as fp32, then fp16, then int8, to `renders/demo.mp4` and `renders/demo.png`. |
| `pnpm test` | Unit tests: safetensors parser, tokenizer against Python, sampler, weight quantization. |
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

Every matmul kernel other than the naive one (`tiled`, `blocked`, `split`, `split-transposed`) goes through the same comparison with the same tolerance, selected for both many rows and one row: the full pass and the cached path (a short prefill, then one-token decode steps) on both prompts. All 16 passes have 123 / 123 tensors within tolerance. These kernels add their products in a different order from the naive one, which changes the rounding, but not for the worse: their worst tensor is at 32% of its tolerance, against 38% for the naive kernel. Greedy generation with the cache matches PyTorch for all 64 tokens with each of them.

The fast layernorm and attention kernels (`others: "fast"`) go through it twice: with the naive matmul, and with everything on (`blocked`, `split`, and the fast kernels). Since stage 3b every one of these configurations, the four matmul kernels included, is also run as a cached prefill of the whole prompt, so each has three passes per prompt: the full pass, the whole prompt as one cached prefill, and a short prefill followed by one-token decode steps. All 36 passes have 123 / 123 tensors within the same, unchanged tolerance. The fast kernels split each sum across invocations, which reorders it again; their worst tensor is `h.11.mlp.act` at 50% of its tolerance in one pass and under 38% in the others. Greedy generation with the cache matches PyTorch for all 64 tokens with the fast kernels, with and without the fast matmuls.

The quantized weight precisions (`fp16`, `int8`, `int8-mixed`, `int8-tensor`) are each compared with PyTorch running the same quantized weights, after checking by SHA-256 that the weights on the GPU are byte for byte the ones PyTorch used. All 24 passes have 123 / 123 tensors within tolerance; the details and the one adjustment to the rule are under stage 4.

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
  model/quantize.ts         fp16 and int8 quantization of the matmul weights, in the browser
  engine/
    kernels/*.wgsl          one compute shader per operation
    matmul.ts               the matmul kernels the options can name
    precision.ts            rewrites a kernel's fp32 source to read fp16 or int8 weights
    engine.ts               chains the kernels into a forward pass; runtime options live here
    generate.ts             token-by-token generation loop
    sample.ts               greedy, temperature, top-k (on the CPU, from the read-back logits)
  compare/                  reference loading and the per-tensor comparison
  bench/                    kernel-level measurements and the kernels that exist only for them
  pages/                    generate page, comparison page, benchmark page
python/dump_reference.py    the PyTorch reference, at fp32 and with each precision's quantized weights
python/quantize.py          the same quantization rules as model/quantize.ts
python/dump_quality.py      PyTorch's logits and quality numbers over four passages
python/int8_scale_choices.py  which int8 scale costs what, in PyTorch
python/rounding_scale_check.py  how far PyTorch and the blocked kernel's order land from an exact matmul
scripts/                    fetch-weights, inspect-weights, compare, bench, chart, record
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
| `matmul_tiled` | `x @ W + b` through tiles in workgroup storage | 32 x 32 per workgroup, one output each |
| `matmul_blocked` | `x @ W + b` with 16 sums in registers | one per 4 x 4 block of outputs |
| `matvec_split` | `x @ W + b` for one row | 64 per output (or per 4 outputs), each summing a slice |
| `transpose` | an (n, k) copy of a weight matrix, made once when a kernel asks for it | one per element |
| `layernorm_parallel` | the same as `layernorm` | 64 per row, each taking a 12-element slice |
| `softmax_parallel` | the same as `softmax` | 64 per row, each taking a slice |
| `attention_scores_blocked` | the same as both scores kernels, for many rows | one per 4 queries x 4 keys |
| `attention_mix_blocked` | the same as both mix kernels, for many rows | one per 4 rows x 4 outputs |
| `attention_mix_split` | the same as both mix kernels, for one row | 64 per 4 outputs, each summing a slice of the positions |

A block is: `layernorm -> matmul (QKV) -> attention_scores -> softmax -> attention_mix -> matmul (output projection) -> add -> layernorm -> matmul -> gelu -> matmul -> add`. A forward pass is 147 dispatches encoded into one command buffer and submitted once; it resolves when the last position's logits have been read back.

Scratch buffers are allocated once at the model's 1024-token capacity and reused by every block and every pass. Only the sequence length inside each kernel's uniform params changes from token to token, so the per-token JavaScript cost is small and the baseline measures the kernels.

**The KV cache** is a second plan over the same kernels. Each layer gets a cache buffer with one row per position holding that position's key and value. `engine.extend(newTokens)` runs only the new rows: it projects them to Q, K, V, appends their K and V to the cache, and attends from the new rows' queries over everything cached. The first call after `engine.reset()` is the prefill over the whole prompt; each later call passes one token. Everything outside attention (layernorm, the four matmuls, GELU, the residual adds, the output head) is the same kernel as in the full pass, run on one row instead of all of them. The full pass, `engine.forward(tokens)`, is unchanged and still the default.

**Runtime switches** (`EngineOptions` in `src/engine/engine.ts`):

- `matmul` and `matvec` pick the matmul kernel for passes over many rows (prefill, and every pass without the KV cache) and for passes over exactly one row (a decode step with the cache). Both take a name from the `MATMUL_KERNELS` table in `src/engine/matmul.ts`: `naive`, `tiled`, `blocked`, `split`, or `split-transposed`. Every kernel has the same bindings and is correct for any number of rows, so any name works in either place; stage 3 below is about which is fast where. A new kernel is a new WGSL file and one more entry.
- `logits: "all" | "last"`. `"all"` is the baseline: logits for every position, as a plain forward pass computes. `"last"` computes them for the final position only, the only row generation reads. It is here so that when the KV cache lands, the part of its speedup that comes merely from not computing unused logits can be told apart from the part that comes from caching.

- `others: "naive" | "fast"` picks the kernels that are not matmuls: layernorm and attention's scores, softmax, and mix. `"naive"` is the first eleven rows of the table above. `"fast"` uses the last five: layernorm and softmax shared by a workgroup per row, the mix shared the same way for one row and blocked for many, and the scores blocked for many rows (for one row the naive scores kernel is already one short loop per invocation, so it stays). Stage 3b below.

- `kvCache: false | true`. Off, generation calls `forward` on the whole sequence for every token. On, it calls `extend` as described above.

- `precision: "fp32" | "fp16" | "int8" | "int8-mixed" | "int8-tensor"` is how the matmul weights are stored on the GPU. `"fp32"` is the checkpoint as it is. The others are quantized copies made in the browser when selected, read by the `blocked` and `split` kernels only; the arithmetic stays fp32. Stage 4 below.

`engine.setOptions()` switches at runtime; the page exposes `logits`, `matmul`, `matvec`, and `precision` as dropdowns and `kvCache` and `others` as checkboxes, and lists each finished run with its settings and speed so two runs can be compared side by side.

## Stage 2: what the KV cache changes

![Tokens per second and milliseconds per token against sequence length for the baseline, last-position logits, and the KV cache](docs/stage2/kv-cache.png)

Without the cache the cost of a token grows with the sequence, because every token reruns all of it. With the cache a token costs nearly the same at length 1000 as at length 20.

Conditions for every number in this section, unless a line says otherwise:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on AC power, Low Power Mode off, read with `pmset` before and after each run. All three configurations were measured in one session, 2026-11-27, 3 runs each.
- **Browser:** Chrome 158.0.8127.37 headless, WebGPU adapter `apple / metal-3`.
- **Workload:** prompt `Hello, I'm a language model,` (8 tokens), greedy, fp32, naive matmul. Generated ids are checked against PyTorch's greedy output in the same run.
- **Timing:** wall-clock `performance.now()` around each token, from starting its pass to holding the sampled id after the logits readback (`mapAsync`). Shader compilation is excluded by an untimed warm-up.
- **Prefill and decode are separate.** Prefill is the first token, whose pass processes the whole prompt. Decode is every token after it.

The three configurations: **baseline** (no cache, logits for every position), **last** (no cache, logits for the last position only), and **KV cache** (which also computes only the last position's logits).

### Decode speed

Decode tokens/sec over the first N new tokens; 3 runs each, median with the range in brackets (`pnpm bench --config <name>`):

| New tokens | Final sequence length | Baseline | Last | KV cache |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 24 | 33.9 (33.0 to 34.2) | 37.8 (36.7 to 38.0) | 40.5 (40.3 to 40.6) |
| 64 | 72 | 23.0 (22.9 to 23.2) | 28.6 (28.2 to 28.8) | 40.3 (40.2 to 40.3) |
| 128 | 136 | 15.0 (15.0 to 15.1) | 19.1 (18.2 to 19.5) | 39.9 (39.8 to 40.1) |
| 256 | 264 | 8.86 (8.83 to 8.86) | 10.6 (10.5 to 11.7) | 39.1 (38.7 to 39.3) |

To the full context, 1000 new tokens (`--tokens 1000`, 3 runs each):

| New tokens | Final sequence length | Baseline | Last | KV cache |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 520 | 4.20 (3.97 to 4.23) | 5.71 (5.63 to 5.89) | 36.7 (36.4 to 37.0) |
| 768 | 776 | 2.82 (2.73 to 2.83) | 3.85 (3.82 to 3.96) | 35.4 (35.2 to 35.6) |
| 1000 | 1008 | 2.15 (2.10 to 2.16) | 2.96 (2.87 to 3.00) | 34.5 (34.3 to 34.6) |

The cost of one token at a given sequence length (median of the 8 tokens before it):

| Sequence length | Baseline | Last | KV cache | Cache vs last | Cache vs baseline |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 31.6 ms | 27.3 ms | 24.7 ms | 1.1x | 1.3x |
| 264 | 205 ms | 173 ms | 26.5 ms | 6.5x | 7.7x |
| 1008 | 946 ms | 715 ms | 33.4 ms | 21x | 28x |

The cache's own gain is the "cache vs last" column. The rest of the gap to the baseline comes from not computing logits nobody reads. At short lengths the cache gains almost nothing, because a pass of any size costs about 24 ms here; the breakdown below shows why.

**These tables were measured twice.** The numbers above and below are the second measurement, in the stage 3 session, with 3 runs of everything. The first had one run each of the two uncached configurations to the full context, and it was slower in some places and not in others: its baseline decode rates were 9 to 37% lower, its last-position rates were within 11% either way, both took 20 to 23% longer per token at length 1008 (1136 ms and 879 ms), and its prefill passes of 256 tokens and more took 26 to 56% longer. The KV-cache decode rates agreed within 5% both times. The first measurement's files are in git history at commit `d83c93d`.

**Sustained load is slower than a short burst on this Mac.** One pass over 1000 tokens takes 575 ms measured on its own (the prefill table below), but 690 to 740 ms as a step near the end of an uncached generation run, rising from the first run to the third. Measured directly: a 256-token pass that takes 143 ms took 209 ms right after two minutes of continuous full GPU load, and was back at 142 ms a minute later. That fits thermal or power management; it was not measured directly, and `pmset -g therm` reported no warning. So the uncached numbers above are sustained-load numbers, which is what a long uncached generation really costs. The same effect would explain the first measurement's slower prefill passes, if they were taken in the slowed state; that is likely, not established. The KV-cache runs and the short single-pass measurements are not affected.

### Prefill

One pass over a prompt, ending when the last position's logits are read back; 5 repetitions, median (`pnpm bench --mode prefill --configs baseline,last,kv-cache`). The prompt is the benchmark sentence repeated to the given length.

| Prompt tokens | Baseline | Last | KV cache | KV cache, prompt tokens/sec |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 24.6 ms | 24.3 ms | 24.6 ms | 325 |
| 32 | 37.2 ms | 31.3 ms | 31.7 ms | 1,009 |
| 128 | 104 ms | 78.0 ms | 77.1 ms | 1,660 |
| 256 | 196 ms | 143 ms | 142 ms | 1,805 |
| 512 | 393 ms | 280 ms | 279 ms | 1,838 |
| 1000 | 801 ms | 575 ms | 577 ms | 1,732 |

A cached prefill costs the same as an uncached last-position pass, as it should: it is the same work plus copying keys and values into the cache. On the 8-token benchmark prompt, time to first token in the generation runs was 25.0 ms with the cache, 24.8 ms for last, and 25.3 ms for the baseline.

Prefill and decode behave very differently. A 256-token prefill processes 1,805 tokens/sec, about 0.55 ms per token, while a cached decode step takes about 25 ms for one token. The same kernels are 45 times more efficient per token when they have many rows to work on. Stage 3 is about why.

### Where a cached token's time goes

`pnpm bench --mode breakdown` measures ordinary cached decode steps at several cache lengths, the same step with every dispatch emptied (uniform writes, encoding, submission, 159 empty passes, and the readback, with no kernel work), and the GPU time of every kernel with timestamp queries. For that last part Chrome is started with `--enable-webgpu-developer-features`, which stops it rounding timestamps to 100 microseconds. Medians of 24 ordinary steps, 24 emptied steps, and 8 profiled steps per column; milliseconds unless stated. This is the naive matmul; stage 3 has the same table with the faster kernel.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode step, wall-clock** | **24.2** | **25.1** | **25.9** | **27.8** | **31.7** |
| Tokens/sec | 41.3 | 39.8 | 38.6 | 36.0 | 31.5 |
| JavaScript: uniform writes, encode, submit | 0.2 | 0.3 | 0.2 | 0.2 | 0.2 |
| Same step with every dispatch emptied | 0.8 | 1.1 | 0.8 | 0.8 | 0.8 |
| GPU, first kernel start to last kernel end | 24.1 | 24.8 | 25.8 | 27.9 | 31.5 |
| GPU, sum of the kernels' own time | 23.3 | 23.9 | 25.1 | 27.1 | 30.9 |
| MLP matmul 2, 3072 to 768 (12 dispatches) | 10.15 | 10.15 | 10.14 | 10.14 | 10.15 |
| Layernorm (25) | 3.71 | 3.71 | 3.73 | 3.70 | 3.69 |
| MLP matmul 1, 768 to 3072 (12) | 2.65 | 2.63 | 2.64 | 2.66 | 2.64 |
| QKV projection matmul, 768 to 2304 (12) | 2.62 | 2.63 | 2.62 | 2.64 | 2.62 |
| Attention output matmul, 768 to 768 (12) | 2.59 | 2.58 | 2.56 | 2.57 | 2.57 |
| Output head matmul, 768 to 50257 (1) | 0.82 | 0.82 | 0.83 | 0.82 | 0.82 |
| Attention softmax (12) | 0.19 | 0.55 | 1.25 | 2.40 | 4.55 |
| Attention mix over cached values (12) | 0.19 | 0.47 | 0.96 | 1.84 | 3.36 |
| Attention scores over cached keys (12) | 0.10 | 0.10 | 0.12 | 0.19 | 0.30 |
| Residual add, GELU, cache append, embedding (49) | 0.17 | 0.20 | 0.15 | 0.17 | 0.18 |

A logits readback with no kernels at all takes 0.2 ms, and an empty submit takes 0.1 ms.

What this says:

- **The limit is kernel time, not overhead.** Of a 24.2 ms step, 23.3 ms is the kernels themselves. Everything else (159 uniform writes, encoding, submission, the passes' fixed cost, the readback) is about 0.8 ms, 3% of the step.
- **Four matmuls per block are 74% of the step** (18.0 of 24.2 ms), and the second MLP matmul alone is 42%.
- **A matmul's time follows the length of its inner loop, not how much it reads.** The three matmuls with a 768-long inner loop take about 0.22 ms per dispatch whether they produce 768, 2304, or 3072 outputs. The one with a 3072-long inner loop takes 0.85 ms, four times as long. That is about 0.28 microseconds per inner-loop step. With one row there are only 768 to 3072 invocations, each walking its whole column of the weight matrix one element at a time with a stride of a full row, so the dispatch takes as long as one invocation's serial loop and most of the GPU has nothing to do. Stage 3 separates the stride from the small invocation count.
- **The output head is the counter-example.** It reads 154 MB, 31% of all the weight bytes, in 0.82 ms, because it has 50,257 invocations each reading a contiguous row.
- **Layernorm is 15% of the step** for the same reason in its purest form: one invocation normalizes a whole row with three serial loops, about 0.15 ms each time, 25 times per token.
- **The cached rate is not perfectly flat, and attention is what grows.** From 16 to 980 cached positions a step gains 7.5 ms. Softmax (+4.4 ms), the mix over cached values (+3.2 ms), and the scores (+0.2 ms) account for it: softmax is one invocation per head walking every cached position, and the mix is one invocation per output element doing the same. Everything else is constant.

### Achieved memory bandwidth

One cached decode step reads 494.6 MB of weights: every block's parameters once, the whole embedding table once for the output head, the final layernorm, and one row of position embeddings. It also reads the cached keys and values, 73.7 kB per cached position.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weights: MB per token x tokens/sec | 20.4 GB/s | 19.7 | 19.1 | 17.8 | 15.6 |
| Weights plus cached keys and values | 20.5 GB/s | 20.0 | 19.8 | 19.1 | 17.9 |

About 20 GB/s is 8% of the 252 GB/s this GPU was measured to read at (stage 3), and 7% of the 273 GB/s Apple quotes for the M4 Pro's memory, a figure not verified in this project. The kernels differ widely: the output head moves its 154 MB at about 189 GB/s, while the second MLP matmul moves 113 MB at about 11 GB/s. So cached decode with the naive matmul is far from bandwidth-bound; it is held back by the shape of the naive matmul when there is only one row.

### On battery in Low Power Mode

The Mac went back to battery partway through the session, so these were measured there, for the record. Same workload, 1000 new tokens, 3 runs each:

| | Decode tok/s over 16 | over 256 | over 1000 |
| --- | ---: | ---: | ---: |
| Last (no cache) | 32.9 | 7.82 | 2.05 |
| KV cache | 38.5 | 37.5 | 34.1 |

Low Power Mode costs the uncached path about a third of its speed (2.05 against 2.96 tokens/sec over 1000 tokens on AC) and the cached path almost nothing (34.1 against 34.5): a cached step's kernel time is the same 23 ms in both power states. The raw runs are in `docs/stage2/low-power/`.

All raw per-token timings and profiles for this section are committed in `docs/stage2/`.

## Stage 3: matmul kernels for prefill and for decode

![Four panels: each matmul kernel's multiply-adds per second with 1,024 rows, each kernel's weight bytes read per second with one row against the measured read peak, prefill tokens per second against prompt length, and decode tokens per second against sequence length](docs/stage3/kernels.png)

A matmul in prefill and a matmul in decode are the same formula and two different problems. In prefill the input has one row per prompt token, so every weight is used once per row and the work is arithmetic. In a cached decode step the input has one row, so every weight is used once and the work is reading 494 MB of weights. One kernel does not win both. This stage adds a kernel for each, measures them apart, and measures how fast this GPU can read memory at all.

**Result.** A 1000-token prefill goes from 570 ms to 171 ms (3.3x) with the `blocked` kernel. A cached decode step goes from 24.7 ms to 7.8 ms, 40 to 129 tokens/sec (3.2x), with the `split` kernel. Each kernel does little in the other's place: `split` leaves prefill at 578 ms, and `blocked` alone takes decode only to 77 tokens/sec.

Conditions for every number in this section:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on AC power, Low Power Mode off, read with `pmset` before and after every run. Everything here and the re-measured stage 2 tables come from one session, 2026-11-27.
- **Browser:** Chrome 158.0.8127.37 headless, WebGPU adapter `apple / metal-3`, fp32.
- **Kernel-level timing:** GPU time of a single dispatch from timestamp queries (Chrome started with `--enable-webgpu-developer-features` so they are not rounded), median of the timed repetitions. Every case's output is checked against an fp64 result; the largest error over all cases is 1.1e-6.
- **End-to-end timing:** as in stage 2, wall-clock around each pass until the logits readback has resolved, after an untimed warm-up. 3 runs for decode, 5 repetitions for prefill, medians.

### The kernels

Both options take any of these names. `matmul` is used when a pass has many rows, `matvec` when it has exactly one.

| Name | How it works | Memory |
| --- | --- | --- |
| `naive` | One invocation per output element, walking the whole inner dimension: 2 loads from the buffers for each multiply-add. | none |
| `tiled` | The classic tiled matmul. A workgroup of 32 x 32 invocations copies a 32 x 128 piece of the input and a 128 x 32 piece of the weights into workgroup storage, then every invocation reads its row and its column from there. Each value fetched from the big buffers is used 32 times. Uses all 32,768 bytes of workgroup storage and 1,024 invocations per workgroup, both above the WebGPU defaults, so the device requests those limits. | none |
| `blocked` | One invocation computes a 4 x 4 block of outputs (4 rows by 4 columns) and keeps all 16 sums in registers. Each loop step loads 8 `vec4`s for 64 multiply-adds. No workgroup storage, no barriers. | none |
| `split` | For one row. 64 invocations share each group of 4 outputs: each sums its own short slice of the inner dimension, leaves the partial sum in workgroup storage, and one of them adds the 64 partials. | none |
| `split-transposed` | The same, reading an (n, k) copy of each weight matrix in which every output's weights are contiguous. The copies are made on the GPU when the kernel is first selected and freed when no selected kernel needs them. | +339.7 MB |

The output head's table is stored (n, k) already, and every kernel reads it in place.

### Each kernel alone, many rows

One dispatch at GPT-2's four block shapes with 1,024 rows (`pnpm bench --mode kernels`). Time in ms; the last two columns are the four shapes together, as time and as billions of multiply-adds per second. With 1,024 rows the weights are 28 MB used 1,024 times over, so bytes of weights per second says nothing here; it is the measure for one row, below.

| Kernel | 768 to 2304 | 768 to 768 | 768 to 3072 | 3072 to 768 | All four | Multiply-adds/s | vs naive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 10.08 | 3.44 | 13.47 | 13.62 | 40.6 | 178 billion | 1.0x |
| `tiled` (32 x 32, depth 128) | 3.95 | 1.32 | 5.45 | 5.48 | 16.2 | 447 billion | 2.5x |
| `blocked` | 1.45 | 0.50 | 1.87 | 1.91 | 5.7 | 1,266 billion | 7.1x |
| `split` | 9.00 | 2.98 | 12.75 | 16.26 | 41.0 | 177 billion | 1.0x |
| `split-transposed` | | | | | 68.7 | 106 billion | 0.6x |

The tiled kernel wins over the naive one, 2.5x, and it is not what wins the many-row case. To find the mechanism, these variants exist only in the benchmark (`src/bench/`), each changing one thing:

| Variant, 1,024 rows, four shapes together | Time | Multiply-adds/s | vs naive |
| --- | ---: | ---: | ---: |
| Naive on an (n, k) copy: contiguous weights, nothing else changed | 41.0 ms | 177 billion | 1.0x |
| One output per invocation as a `vec4` dot product of contiguous runs | 42.4 ms | 171 billion | 1.0x |
| 4 adjacent outputs per invocation: 2 loads for 4 multiply-adds | 14.0 ms | 517 billion | 2.9x |
| Tiled, 16 x 16 invocations, depth 16 (fits the default limits) | 17.8 ms | 406 billion | 2.3x |
| `blocked`: 4 x 4 outputs per invocation, 8 loads for 64 multiply-adds | 5.7 ms | 1,266 billion | 7.1x |
| Blocked on the (n, k) copy | 8.0 ms | 910 billion | 5.1x |
| Blocked, 8 x 4 outputs per invocation | 8.0 ms | 909 billion | 5.1x |

**The mechanism is fewer loads per multiply-add.** Laying the weights out contiguously changes nothing with many rows, and neither does turning the inner loop into `vec4` dot products. What changes the speed is how many multiply-adds each loaded value takes part in before it is dropped: the naive kernel loads two values for every multiply-add; computing 4 outputs at once reuses each input value 4 times and is 2.9x faster; a 4 x 4 block reuses every loaded value 4 times from a register and is 7.1x faster. The tiled kernel aims at the same thing, reuse, but through workgroup storage: every multiply-add still loads two values, now from the tile instead of the buffer, and each piece costs a copy and two barriers. That is why it gains 2.5x and not 7x. Going past 4 x 4 did not help.

### Each kernel alone, one row

One dispatch with one row, the shape of a decode step. Here each dispatch reads a different copy of the weights (256 MB of copies), so no dispatch finds its matrix still in a cache; a decode step reads every matrix once per token, which is this situation. Repeating the same matrix instead makes `split` look like 362 GB/s, more than memory can deliver, so that measurement is not used.

| Kernel | 768 to 2304 | 768 to 768 | 768 to 3072 | 3072 to 768 | All four | Weights read | vs naive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 0.211 | 0.211 | 0.214 | 0.832 | 1.468 ms | 19 GB/s | 1.0x |
| `tiled` | 0.142 | 0.061 | 0.171 | 0.232 | 0.607 ms | 47 GB/s | 2.4x |
| `blocked` | 0.080 | 0.076 | 0.084 | 0.289 | 0.530 ms | 53 GB/s | 2.8x |
| `split` | 0.034 | 0.014 | 0.045 | 0.047 | 0.139 ms | 203 GB/s | 10.6x |
| `split-transposed` | 0.036 | 0.014 | 0.045 | 0.044 | 0.139 ms | 204 GB/s | 10.6x |

All four shapes together are 7.08 million multiply-adds and 28.3 MB of weights, so `split` runs at 51 billion multiply-adds per second: 4% of what `blocked` reaches with many rows. With one row the arithmetic is not the limit.

Stage 2 left two suspects for the naive kernel's slowness with one row: it reads each output's weights with a stride of a whole row, and it has only as many invocations as outputs, each walking a long serial loop. A scalar version of the split kernel separates them, changing one at a time:

| One row, four shapes together | Time | Weights read | vs naive |
| --- | ---: | ---: | ---: |
| Naive: strided weights, one invocation per output | 1.468 ms | 19 GB/s | 1.0x |
| Contiguous weights only (naive on the (n, k) copy) | 0.427 ms | 66 GB/s | 3.4x |
| More invocations only (64 per output, weights as stored) | 0.242 ms | 117 GB/s | 6.1x |
| Both | 0.149 ms | 189 GB/s | 9.9x |
| `split` as shipped (64 invocations per 4 outputs, `vec4` loads, weights as stored) | 0.139 ms | 203 GB/s | 10.6x |

**Both suspects were real, and the invocation count mattered more:** 6.1x on its own against 3.4x for contiguous weights, 9.9x together. The shipped kernel gets the contiguity without a copy: in the stored (k, n) layout, 4 adjacent outputs' weights for one k are one `vec4`, so an invocation that computes 4 outputs reads contiguous memory. That is why `split-transposed` and its 340 MB buy nothing; it stays as an option so the comparison can be rerun.

The output head (768 to 50257, 154 MB, one row): naive 0.817 ms (189 GB/s), `split` 0.605 ms (255 GB/s), `blocked` 0.760 ms, `tiled` 3.532 ms.

Between one row and 1,024, all four shapes together, in billions of multiply-adds per second:

| Rows | 1 | 16 | 128 | 1,024 |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 5 | 95 | 166 | 178 |
| `tiled` | 12 | 188 | 448 | 447 |
| `blocked` | 13 | 287 | 1,162 | 1,266 |
| `split` | 51 | 171 | 178 | 177 |

### How fast this GPU can read memory

`pnpm bench --mode roofline` runs a kernel that does nothing but read: every invocation adds up one contiguous run of a large buffer and writes one number. Swept over buffer size, run length, and workgroup size, 12 repetitions each, median.

| Buffer | Best rate | At |
| ---: | ---: | --- |
| 64 MB | **252 GB/s** | 128-byte runs, workgroups of 256 |
| 256 MB | 248 GB/s | 128-byte runs, workgroups of 256 |
| 1 GB | 237 GB/s | 128-byte runs, workgroups of 64 |

**The measured peak is 252 GB/s.** Apple quotes 273 GB/s for the M4 Pro's memory, which this project has not verified; 252 is 92% of it. The output head with the `split` kernel reads at 255 GB/s, so the practical ceiling through WebGPU on this Mac is about 250 GB/s. This is the denominator for achieved bandwidth from here on.

The same sweep shows the one-row effect in isolation. With 256 MB and workgroups of 64, runs of 32 to 1,024 bytes per invocation read at 217 to 243 GB/s; 64 kB runs read at 148 GB/s, and 1 MB runs at 28 GB/s. Few invocations each walking a long run cannot use the memory system, whatever the kernel computes.

### End to end: prefill

One pass over the prompt with the KV cache on and last-position logits, 5 repetitions, median (`pnpm bench --mode prefill --configs kv-cache,kv-cache+tiled,kv-cache+blocked,kv-cache+split`):

| Prompt tokens | `naive` | `tiled` | `blocked` | `split` | `blocked`, prompt tokens/sec |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 24.0 ms | 13.5 ms | 12.7 ms | 10.7 ms | 630 |
| 32 | 31.2 ms | 14.4 ms | 13.5 ms | 22.5 ms | 2,370 |
| 128 | 77.1 ms | 34.0 ms | 20.0 ms | 70.0 ms | 6,400 |
| 256 | 141 ms | 63.2 ms | 32.2 ms | 136 ms | 7,950 |
| 512 | 275 ms | 131 ms | 67.9 ms | 275 ms | 7,541 |
| 1000 | 570 ms | 297 ms | 171 ms | 578 ms | 5,848 |

GPU time by kernel for the 1000-token prefill, ms:

| | `naive` | `tiled` | `blocked` |
| --- | ---: | ---: | ---: |
| The four block matmuls | 468 | 196 | 70 |
| Attention: scores, softmax, mix | 92 | 92 | 92 |
| Layernorm, output head, the rest | 8 | 7 | 7 |
| Sum | 568 | 295 | 169 |

The matmuls were 83% of a long prefill and are now 41%. Attention, which this stage did not touch, is 54% of it, and it is why tokens/sec falls again past 256 tokens: its cost grows with the square of the prompt length.

Without the KV cache every pass has many rows, so `blocked` helps there as well: over 256 new tokens, 42.7 tokens/sec against 10.6 with last-position logits, and 33.3 against 8.86 for the baseline.

### End to end: decode

KV cache on, the 8-token prompt, greedy, ids checked against PyTorch in every run; tokens/sec over the first N new tokens, 3 runs, median with the range in brackets (`pnpm bench --config kv-cache --matmul <name> --matvec <name>`):

| `matmul` / `matvec` | over 16 | over 64 | over 128 | over 256 | One token at length 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive` / `naive` | 40.5 (40.3 to 40.6) | 40.3 | 39.9 | 39.1 (38.7 to 39.3) | 24.7 ms |
| `tiled` / `tiled` | 61.4 (61.1 to 61.7) | 60.7 | 60.0 | 58.5 (58.0 to 58.6) | 16.3 ms |
| `blocked` / `blocked` | 76.6 (75.9 to 80.7) | 75.1 | 73.6 | 71.4 (70.4 to 71.8) | 12.9 ms |
| `blocked` / `split` | 128.5 (127.4 to 133.2) | 125.0 | 121.7 | 114.4 (109.2 to 114.6) | 7.8 ms |
| `blocked` / `split-transposed` | 128.3 (122.1 to 131.1) | 125.9 | 121.1 | 114.1 (109.9 to 115.7) | 7.9 ms |

To the full context, 1000 new tokens, 3 runs:

| `matvec` | over 512 | over 768 | over 1000 | One token at length 1008 |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 36.7 | 35.4 | 34.5 (34.3 to 34.6) | 33.4 ms |
| `split` | 104.5 (104.3 to 105.0) | 95.2 | 87.7 (87.7 to 88.6) | 15.2 ms |
| `split-transposed` | 104.0 | 94.3 | 87.5 | 15.4 ms |

On the page, in headed Chrome with a 413-token prompt and 100 sampled tokens (the recorded demo): prefill 226 ms, 109 ms, and 60 ms with `naive`, `tiled`, and `blocked`, and decode 36 tokens/sec with `naive` against 87 with `split`.

### Why prefill and decode respond differently

Every weight is 4 bytes and takes part in one multiply-add per input row.

- **Decode has one row.** That is 0.25 multiply-adds per byte of weights read. A token needs 123.5 million multiply-adds, which the blocked kernel's arithmetic rate would finish in a tenth of a millisecond, and 494 MB of weights, which at this GPU's 252 GB/s takes 1.96 ms. The reading costs twenty times the arithmetic. Decode is **memory-bound**: the GPU waits on memory, and the only way to go faster in fp32 is to read the weights at closer to full speed.
- **Prefill has T rows.** That is T / 4 multiply-adds per byte: 250 for a 1000-token prompt. The same 340 MB of block weights now feed 84.9 billion multiply-adds. Reading them once takes 1.4 ms at peak speed and the arithmetic takes 67 ms at the blocked kernel's rate. Prefill is **compute-bound**: memory speed is irrelevant, and the way to go faster is to do more arithmetic per load.

So the two kernels attack different limits, and each is nearly useless against the other's. `blocked` makes arithmetic cheap, which is what prefill needs, and with one row it has 192 to 768 invocations each walking a long serial loop, the naive kernel's problem again. `split` spreads one row's read across 16 times as many invocations as the naive kernel, each with a short run to read, so the read can use the whole memory system, which is what decode needs, and with many rows it does the same two loads per multiply-add as the naive kernel.

Where each now sits against the measured peak:

| | `naive` | Now | The limit |
| --- | ---: | ---: | --- |
| Decode: all matmul weights, 494 MB per token | 18.8 ms, 26 GB/s | 2.36 ms, **210 GB/s** | 252 GB/s measured peak, 1.96 ms. Now at 83% of it. |
| Prefill, 1000 tokens: block matmuls | 468 ms, 181 billion multiply-adds/s | 70 ms, **1,217 billion** | Arithmetic rate. 340 MB of weights in 70 ms is under 5 GB/s, 2% of the peak. |

The two limits cross at about 20 rows: that is where the arithmetic, at the blocked kernel's best rate of 0.067 ms per row, takes as long as reading the block weights once at peak speed. Measured, `split` is still ahead for an 8-token prefill (10.7 ms against 12.7 ms) and `blocked` is ahead at 16 rows in the kernel measurements. The engine uses `matvec` for exactly one row and `matmul` for everything else.

For decode, matmul time is now within 20% of what fp32 weights allow on this machine. Going further means reading fewer bytes: fp16 halves them and int8 quarters them, which is stage 4's subject.

### Where a cached token's time goes now

The stage 2 breakdown again, with `matmul: blocked` and `matvec: split` (`pnpm bench --mode breakdown --matvec split`); milliseconds unless stated:

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode step, wall-clock** | **7.6** | **8.3** | **9.2** | **11.4** | **14.9** |
| Tokens/sec | 131.6 | 120.5 | 108.7 | 87.7 | 67.1 |
| JavaScript: uniform writes, encode, submit | 0.2 | 0.2 | 0.2 | 0.3 | 0.2 |
| Same step with every dispatch emptied | 0.8 | 0.8 | 0.7 | 1.0 | 0.8 |
| GPU, first kernel start to last kernel end | 7.6 | 8.1 | 9.2 | 11.6 | 14.8 |
| GPU, sum of the kernels' own time | 6.9 | 7.5 | 8.6 | 10.8 | 14.1 |
| Layernorm (25 dispatches) | 3.71 | 3.70 | 3.69 | 3.73 | 3.69 |
| Output head matmul, 768 to 50257 (1) | 0.61 | 0.61 | 0.62 | 0.62 | 0.68 |
| MLP matmul 1, 768 to 3072 (12) | 0.57 | 0.57 | 0.57 | 0.65 | 0.58 |
| MLP matmul 2, 3072 to 768 (12) | 0.55 | 0.56 | 0.55 | 0.59 | 0.54 |
| QKV projection matmul, 768 to 2304 (12) | 0.45 | 0.46 | 0.45 | 0.48 | 0.44 |
| Attention output matmul, 768 to 768 (12) | 0.18 | 0.19 | 0.19 | 0.21 | 0.19 |
| Attention softmax (12) | 0.17 | 0.51 | 1.16 | 2.25 | 4.06 |
| Attention mix over cached values (12) | 0.19 | 0.47 | 0.98 | 1.81 | 3.36 |
| Attention scores over cached keys (12) | 0.10 | 0.10 | 0.12 | 0.22 | 0.29 |
| Residual add, GELU, cache append, embedding (49) | 0.14 | 0.14 | 0.14 | 0.14 | 0.14 |
| Weights: MB per token x tokens/sec | 65.1 GB/s | 59.6 | 53.8 | 43.4 | 33.2 |

What is left (stage 3b, the next section, takes on the first two before stage 4):

- **The matmuls went from 18.8 ms to 2.36 ms** of a step, 8x, and from 78% of the step to 31%. The second MLP matmul went from 10.15 ms to 0.55 ms.
- **Layernorm is now the largest single cost: 3.7 ms, 49% of a short-context step.** Nothing about it changed; everything around it shrank. It is one invocation per row with three serial loops over 768 values, the same shape of problem the split kernel fixes for matmul. It was out of scope for this stage and is not fixed.
- **Attention's serial loops are the second.** Softmax and the mix over cached values grow with the cache, from 0.36 ms at 16 positions to 7.4 ms at 980, half of the step there. They are why the cached rate now falls from about 130 tokens/sec to 67 across the context, where with the naive matmul the same growth was hidden under 18 ms of matmul. Also out of scope and not fixed.
- **Fixed overhead is 0.8 ms**, about 10% of a short step now, against 3% before.
- **Whole-step bandwidth is 65 GB/s**, 26% of the peak, against 20 GB/s before. The matmuls alone run at 210 GB/s; the gap between the two numbers is layernorm, attention, and overhead, none of which read weights.

All raw timings and profiles for this section are committed in `docs/stage3/`.

## Stage 3b: layernorm and attention kernels that share each row

![Where one cached decode step's time goes with the naive and the fast layernorm and attention kernels, and prefill and decode speed end to end with each](docs/stage3b/others.png)

After stage 3 the matmuls were no longer the largest cost. Layernorm was 49% of a cached decode step, attention's softmax and mix were half of a step at full context, and attention was 54% of a long prefill. All of it came from one shape: a long serial loop in a few invocations, with most of the GPU idle. This stage gives those kernels the treatment stage 3 gave the matmul, behind one switch, `others: "fast"`.

**Result**, with the KV cache, `blocked` for prefill, and `split` for decode in both columns:

| | `others: "naive"` | `others: "fast"` | |
| --- | ---: | ---: | ---: |
| Decode, first 16 tokens | 138 tokens/sec | **280 tokens/sec** | 2.0x |
| Decode, averaged over 1000 tokens | 93.2 tokens/sec | **259 tokens/sec** | 2.8x |
| One token at sequence length 1008 | 14.6 ms | 4.1 ms | 3.6x |
| Prefill, 1000 tokens | 165 ms | **91.2 ms** | 1.8x |

The cached rate is now nearly flat across the context, 280 tokens/sec at the start and 244 at the end, where before it fell from 138 to 71.

Conditions are those of stage 3: the same Mac on AC power with Low Power Mode off (read before and after every run), Chrome 158.0.8127.37 headless, `apple / metal-3`, fp32, the 8-token prompt and greedy decoding for decode, the same timing. Both columns of every table come from one session on 2026-11-27, shortly after stage 3's. That session ran about 5% faster than stage 3's with identical settings (the naive cached rate was 42.7 tokens/sec against 40.5), so compare columns within this section, not across sections.

### The kernels

| Kernel | Replaces | What changed |
| --- | --- | --- |
| `layernorm_parallel` | `layernorm`: one invocation walks a 768-wide row three times | A workgroup of 64 shares the row. Each invocation sums its 12 elements, one of them combines the 64 partial sums into the mean, the same again for the variance, then each writes its 12 outputs. |
| `softmax_parallel` | `softmax`: one invocation walks a row of up to 1,024 scores three times | The same shape: slice maximum, combined maximum, slice sum of exponentials, combined sum, divide. |
| `attention_mix_split`, one row | the mix: one invocation per output walks every cached position | 64 invocations share each group of 4 outputs and each sums a slice of the positions. 4 adjacent outputs are one `vec4` of a value row, so each probability loaded is used 4 times. |
| `attention_mix_blocked`, many rows | the mix | With many rows the mix is a matrix product, probabilities times values, so it is blocked like the blocked matmul: 4 rows by 4 outputs per invocation, 16 sums in registers. It also stops at the block's own position, since the probabilities after it are exactly zero. |
| `attention_scores_blocked`, many rows | the scores: one invocation per (query, key) pair | Also a matrix product, queries times keys: 4 queries by 4 keys per invocation, 8 `vec4` loads for 64 multiply-adds. Blocks that lie wholly after their queries are not computed. |

For one row the naive scores kernel stays. It is already one invocation per cached key with a 64-step loop, and the breakdown below shows it was never slow.

### Each kernel, before and after

GPU time from timestamp queries, summed over all of that kernel's dispatches in one pass, in ms.

**One row** (a cached decode step; 25 layernorm dispatches, 12 of each attention kernel), by positions already in the cache (`pnpm bench --mode breakdown --matmul blocked --matvec split [--others fast]`):

| | 16 | 100 | 250 | 500 | 980 | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Layernorm, naive | 3.73 | 3.72 | 3.73 | 3.73 | 3.73 | |
| Layernorm, fast | 0.165 | 0.164 | 0.164 | 0.163 | 0.165 | 23x |
| Softmax, naive | 0.165 | 0.483 | 1.105 | 2.110 | 3.911 | |
| Softmax, fast | 0.052 | 0.056 | 0.061 | 0.070 | 0.104 | 3.2x to 38x |
| Mix, naive | 0.184 | 0.473 | 0.951 | 1.761 | 3.315 | |
| Mix, fast | 0.069 | 0.082 | 0.102 | 0.139 | 0.225 | 2.7x to 15x |
| Scores (the naive kernel in both) | 0.098 | 0.106 | 0.121 | 0.190 | 0.289 | |

**Many rows** (one 1000-token prefill; `pnpm bench --mode prefill --configs kv-cache+blocked,kv-cache+blocked+fast`):

| | Naive | Fast | Gain |
| --- | ---: | ---: | ---: |
| Layernorm | 4.22 | 0.78 | 5.4x |
| Attention scores | 28.14 | 5.52 | 5.1x |
| Attention softmax | 11.03 | 7.21 | 1.5x |
| Attention mix | 49.87 | 5.82 | 8.6x |
| The four block matmuls (`blocked` in both) | 67.6 | 67.8 | |
| Everything else | 2.6 | 2.7 | |
| Sum | 163.5 | 89.8 | 1.8x |

Attention is now 21% of a 1000-token prefill instead of 54%, and the matmuls are 75% of it. The softmax gains least; with many rows it already had one invocation per row and thousands of rows, so sharing a row adds little.

### End to end

Prefill, one pass over the prompt, median of 5, ms:

| Prompt tokens | Naive matmul, naive others | Naive matmul, fast others | `blocked`, naive others | `blocked`, fast others | Last column, prompt tokens/sec |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 23.3 | 19.5 | 12.1 | 8.3 | 964 |
| 32 | 30.0 | 25.9 | 13.0 | 8.6 | 3,721 |
| 128 | 73.5 | 68.1 | 18.9 | 13.6 | 9,412 |
| 256 | 136 | 127 | 31.4 | 22.8 | 11,228 |
| 512 | 266 | 245 | 66.1 | 44.0 | 11,636 |
| 1000 | 553 | 479 | 165 | 91.2 | 10,965 |

Decode with the KV cache, tokens/sec over the first N new tokens, 3 runs, median with the range in brackets (`pnpm bench --config kv-cache --matmul blocked --matvec split [--others fast] --tokens 1000`):

| New tokens | `blocked` / `split`, naive others | `blocked` / `split`, fast others |
| ---: | ---: | ---: |
| 16 | 138.0 (135.5 to 139.3) | 279.9 (278.3 to 285.7) |
| 64 | 134.3 (133.3 to 135.7) | 276.2 (275.0 to 287.7) |
| 256 | 122.9 (122.8 to 124.8) | 273.0 (272.4 to 280.4) |
| 512 | 110.6 (110.6 to 112.3) | 268.0 (267.6 to 277.3) |
| 1000 | 93.2 (93.2 to 93.7) | 258.5 (257.9 to 262.9) |

With the naive matmul the same switch takes cached decode from 42.7 to 50.7 tokens/sec over 16 tokens and from 41.4 to 50.7 over 256: the 3.6 ms of layernorm it removes is a small part of a 23 ms step there. The order of the stages matters to how each one looks, not to where they end up.

On the page, in headed Chrome with a 413-token prompt and 300 sampled tokens (the recorded demo): prefill 57 ms and decode 84 tokens/sec with the naive kernels, prefill 44 ms and decode 227 tokens/sec with the fast ones. Headless, the same prefill takes 54.5 and 36.5 ms.

### Where a cached token's time goes now, and what quantization can gain

With everything on (`pnpm bench --mode breakdown --matmul blocked --matvec split --others fast`); milliseconds unless stated. The page's clock has a resolution of 0.1 ms, which is coarse for the first two rows now; the per-kernel rows are GPU timestamps.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode step, wall-clock** | **3.4** | **3.5** | **3.5** | **3.6** | **3.9** |
| Same step with every dispatch emptied | 0.7 | 0.7 | 0.8 | 0.7 | 0.7 |
| GPU, sum of the kernels' own time | 2.77 | 2.81 | 2.85 | 2.95 | 3.19 |
| Output head matmul, 768 to 50257 (1 dispatch) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| MLP matmul 2, 3072 to 768 (12) | 0.54 | 0.53 | 0.53 | 0.53 | 0.53 |
| MLP matmul 1, 768 to 3072 (12) | 0.53 | 0.53 | 0.52 | 0.52 | 0.53 |
| QKV projection matmul, 768 to 2304 (12) | 0.41 | 0.41 | 0.41 | 0.41 | 0.41 |
| Attention output matmul, 768 to 768 (12) | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| **All matmuls** | **2.24** | **2.23** | **2.24** | **2.23** | **2.24** |
| Layernorm (25) | 0.17 | 0.16 | 0.16 | 0.16 | 0.17 |
| Attention scores (12) | 0.10 | 0.10 | 0.12 | 0.18 | 0.28 |
| Attention mix (12) | 0.07 | 0.08 | 0.10 | 0.14 | 0.23 |
| Attention softmax (12) | 0.05 | 0.06 | 0.06 | 0.07 | 0.10 |
| Residual add, GELU, cache append, embedding (49) | 0.16 | 0.17 | 0.17 | 0.16 | 0.16 |

Generation pays 3.57 ms per token at short context (279.9 tokens/sec), which also includes picking the token in JavaScript. Of that:

- **2.24 ms, 63%, is the matmuls reading weights.** That is 494 MB in 2.24 ms, **220 GB/s, 87% of the 252 GB/s measured peak**. Reading them at the peak would take 1.96 ms, so the matmuls are within 0.28 ms of what fp32 weights allow.
- **0.54 ms, 15%, is every other kernel**: layernorm 0.17, attention 0.22, the rest 0.16.
- **0.79 ms, 22%, is outside the kernels**: 159 passes, their submission, the readback, and the sampling step. This is now the second largest part, and it does not depend on the weights.

At full context a token costs 4.10 ms; the matmuls are the same 2.24 ms, 55%. Before this stage they were 31% of a short-context step and 16% of a full-context one. Counted over the whole step, weights are read at 138 GB/s, 55% of the peak, against 68 GB/s with the naive kernels.

**The prediction for stage 4.** If halving the bytes halves the matmul time and nothing else changes, a token costs 3.57 - 1.12 = 2.45 ms. If quartering them quarters it, 3.57 - 1.68 = 1.89 ms.

| | fp32 now | fp16, at most | int8, at most |
| --- | ---: | ---: | ---: |
| Short context, ms per token | 3.57 | 2.45 | 1.89 |
| Short context, tokens/sec | 280 | 408 (1.46x) | 529 (1.89x) |
| Full context, ms per token | 4.10 | 2.98 | 2.42 |
| Full context, tokens/sec | 244 | 336 (1.38x) | 413 (1.69x) |
| The same bounds without this stage, short context | | 1.18x | 1.30x |
| The same bounds without this stage, full context | | 1.09x | 1.14x |

These are upper bounds, and there are two reasons to expect less. Dequantizing costs arithmetic that fp32 does not do. And the matmuls stop being memory-bound at some point: a quarter of 2.24 ms is 0.56 ms for 123.5 million multiply-adds, 220 billion per second, and the `split` kernel as written reached 177 billion per second when it was limited by arithmetic alone (many rows, stage 3). So int8 is likely to hit the arithmetic limit before the memory limit, at about 0.70 ms of matmul and 1.76x; fp16 needs 110 billion per second and should not. Prefill is compute-bound already (the matmuls are 75% of it and read their weights at 2% of the peak), so fewer bytes should not speed it up by themselves; whether narrower arithmetic does is for stage 4 to measure.

Stage 4 measured it: 1.31x from fp16 and 1.42x from int8 at short context, with the reasons for the gap in the next section.

All raw timings and profiles for this section are committed in `docs/stage3b/`.

## Stage 4: weights stored as fp16 and int8

![Where one cached decode step's time goes with fp32, fp16, and int8 weights, decode speed across the context, and memory, speed, and quality side by side](docs/stage4/precision.png)

The claim to test: a decode step is limited by how fast the weights can be read, so storing them in half the bytes should make it much faster. Stage 3b found the matmuls reading 494 MB per token at 87% of this GPU's measured peak, and predicted at most 1.46x from fp16 and 1.89x from int8.

**Result.** The claim is half right. Fewer bytes do make decode faster, but by much less than the bytes shrink, because once the weights are small the matmuls are no longer waiting for memory.

| | fp32 | fp16 | int8 | int8-mixed |
| --- | ---: | ---: | ---: | ---: |
| Model weights on the GPU | 498 MB | 251 MB | 128 MB | 166 MB |
| Weights read per decode token | 495 MB | 248 MB | 125 MB | 163 MB |
| Decode, first 16 tokens | 279 tokens/sec | **366** (1.31x) | **397** (1.42x) | 401 (1.44x) |
| Decode, averaged over 1000 tokens | 259 tokens/sec | 335 (1.29x) | 360 (1.39x) | 360 (1.39x) |
| One token near the end of the context (about 990 tokens) | 4.07 ms | 3.16 ms | 2.98 ms | 2.97 ms |
| Prefill, 1000 tokens | 90.9 ms | **73.8 ms** (1.23x) | 96.2 ms (0.94x) | 96.1 ms (0.95x) |
| Perplexity | 20.35 | 20.36 | 20.72 | 20.33 |
| Next token the same as fp32's | | 99.8% | **85.6%** | 98.0% |
| Greedy tokens equal to fp32's before the first that differs, 5 prompts of 200 | | 200, 200, 200, 200, 18 | 0, 5, 4, 13, 1 | 200, 5, 1, 200, 18 |

`int8` is what was asked for: every matmul weight as one signed byte with a scale per row. `int8-mixed` is the same for the 48 block matrices with the token table kept in fp16; it is here because the quality numbers below show the table is where int8 loses its accuracy.

**Conditions.** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB, on AC power with Low Power Mode off (`pmset` read before every run and recorded in every result). Chrome 158.0.8127.37 headless, adapter `apple / metal-3`. KV cache on, `blocked` for prefill, `split` for decode, the fast layernorm and attention kernels, logits for the last position only. Decode is greedy from the 8-token prompt to 1000 new tokens, wall-clock per token after the logits readback, median of 3 runs. Prefill is one pass until the last logits are read back, median of 5. Everything was measured in one session, 2026-11-27 07:41 to 07:50 UTC, each run in a fresh page with a pause before it; fp32 was run again after the others and gave 276 and 258 tokens/sec against 279 and 259. The log of the session and every raw result are in `docs/stage4/`.

### What was built

`EngineOptions.precision` is `fp32 | fp16 | int8 | int8-mixed | int8-tensor`. `fp32` is the default, and with it the engine binds the same buffers to the same kernels as before.

- **Which tensors.** The 48 block matrices (QKV projection, attention output, and the two MLP matrices in each of 12 blocks) and the token table, which is both the embedding and the output head. Together they are 123.5 million of the model's 124.4 million parameters. Biases, layernorm parameters, and position embeddings stay fp32. Activations, sums, layernorm, and attention are fp32 at every setting.
- **Where the conversion happens.** In the browser, when a precision is selected (`src/model/quantize.ts`). The checkpoint file is not kept after loading, so the engine copies the fp32 weights back from the GPU, quantizes them in JavaScript, and uploads the result as new buffers. That takes **0.25 to 0.30 s for fp16, 2.4 s for int8, 1.7 s for int8-mixed** (headless Chrome, this Mac). An offline script would save those seconds and cost three more model files to download and keep in step; with one fp32 checkpoint, the same page can show every precision.
- **GPU memory.** The fp32 weights stay on the GPU so that switching back is instant and so that the next precision has something to quantize from. One quantized copy is resident at a time: 745 MB in total with fp16, 622 MB with int8, 660 MB with int8-mixed, against 498 MB at fp32. The "model weights" row in the table is what the selected precision reads, the size a build that shipped only that precision would hold.
- **fp16** uses WebGPU's `shader-f16` feature: the weight buffer is `array<vec4<f16>>` and each load is converted to fp32.
- **int8.** WGSL has no 8-bit type, so four weights are packed into one `u32` and `unpack4xI8` turns it back into four integers. That builtin is one of the packed 4x8 integer builtins, a WGSL language feature that Chrome 158 has (`navigator.gpu.wgslLanguageFeatures`), so nothing is unpacked by hand. Its sibling `dot4I8Packed` multiplies two packed vectors and would need int8 activations, which are out of scope. For each row, `scale = max|w| / 127` and `q = round(w / scale)` clamped to -127..127. The kernel adds up `x * q` in fp32 and multiplies the sum by the row's scale once, before the bias.
- **"Per row" means per output.** One scale for the weights that feed one output: a column of a block matrix as stored (the checkpoint keeps them input-by-output), a row of the token table. `int8-tensor` uses one scale for a whole matrix and exists only to show what the per-row scale buys.
- **On the pages.** The Generate page has a "Weights stored as" dropdown. Each finished run stays listed with its speed, its precision, and its text, and when an earlier run had the same prompt, seed, and sampling settings the text is marked from the first token that differs. The Benchmark page shows the chart above and runs `?mode=quality`.
- **The kernels are not copied.** `src/engine/precision.ts` rewrites the fp32 source of `matmul_blocked`, `matvec_split`, and `embedding` for each precision: the weight buffer's declaration, a function around each weight load, and for int8 the multiplication by the scale. It throws if a pattern it expects is missing.

**Which combinations exist.** The quantized precisions need `blocked` or `split` for both `matmul` and `matvec`, the two kernels that read the stored layout four weights at a time. They work with the KV cache on or off, `logits` `all` or `last`, and `others` `naive` or `fast`. `naive`, `tiled`, and `split-transposed` are fp32 only, and the engine refuses the combination with a message that says so.

### Checking the quantized modes

Comparing an int8 engine with fp32 PyTorch would show quantization error and hide everything smaller than it, a kernel bug included. So `pnpm reference` also runs PyTorch with each precision's quantized weights (`python/quantize.py`, the same rules as the browser) and saves the same 123 tensors per prompt in `reference/<precision>/`, with a SHA-256 of every quantized tensor. `pnpm compare` then checks each precision in two steps:

1. **The weights are the same.** The engine reads its quantized buffers back from the GPU and hashes them. All 49 tensors match PyTorch's byte for byte at every precision, so JavaScript and numpy round identically.
2. **The kernels compute the same thing.** The full pass, the whole prompt as a cached prefill, and a short prefill followed by one-token decode steps, on both prompts, with `blocked`, `split`, and the fast kernels.

| | fp16 | int8 | int8-mixed | int8-tensor |
| --- | ---: | ---: | ---: | ---: |
| Quantized tensors identical to PyTorch's | 49 / 49 | 49 / 49 | 49 / 49 | 49 / 49 |
| Passes with 123 / 123 tensors within tolerance | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Worst tensor, as a share of its tolerance | 38% | 38% | 31% | 84% |
| Largest logit error against PyTorch with the same weights | 7.6e-4 | 7.6e-4 | 7.6e-4 | 7.0e-4 |
| Greedy with the cache, tokens matching PyTorch with the same weights | 64 / 64 | 64 / 64 | 64 / 64 | 64 / 64 |

fp32 is unchanged: the same 123 / 123 on both prompts with the same worst cases (27% and 38%), all 36 kernel passes, greedy 64 / 64 with the cache off and on, sampling identical with the cache off and on, and `--inject eps` still caught at the first layernorm.

**One change to the rule, for the quantized checks only.** The tolerance is 10 times the gap between fp32 and fp64 PyTorch at each tensor, and that gap is a single sample of how much the tensor rounds. Where one huge element decides a tensor's largest error, the sample can land near zero. With int8 weights on the short prompt it did: the residual stream's largest element (2,480, in block 2) came out 0.4 fp32 ulps from fp64, where the same element with fp32 weights is 22 ulps away. The engine was 11 ulps from PyTorch there, against a floor of 10, and failed 4 tensors by at most 8%. To tell rounding from a bug, `python/rounding_scale_check.py` recomputes the MLP output behind that element in numpy, from PyTorch's own inputs, adding in the blocked kernel's order: with int8 weights that lands 3.5 ulps from the exact answer where PyTorch lands 1.5, and with fp32 weights PyTorch itself is 18 ulps off. Errors of this size at this element are rounding. So the quantized comparisons take each tensor's rounding scale as the larger of the two measured gaps, with the quantized weights and with the fp32 weights (`withFp32RoundingScale` in `src/compare/compare.ts`). The fp32 comparison is untouched.

### Decode: predicted against measured

Stage 3b's prediction assumed that the time the matmuls take is proportional to the bytes they read. Milliseconds per token; the measured columns are from the generation runs, and the matmul row is GPU timestamps.

| Short context | fp32 | fp16, predicted at most | fp16, measured | int8, predicted at most | int8, measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| All matmuls | 2.24 | 1.12 | **1.40** | 0.56 | **1.20** |
| One token | 3.57 | 2.45 | **2.72** | 1.89 | **2.49** |
| Tokens/sec | 279 | 408 (1.46x) | **366 (1.31x)** | 529 (1.89x) | **397 (1.42x)** |
| Full context, one token | 4.07 | 2.98 | 3.16 | 2.42 | 2.98 |
| Full context, tokens/sec | 246 | 336 (1.38x) | 317 (1.29x) | 413 (1.69x) | 335 (1.36x) |

Stage 3b also said int8 would probably stop at about 1.76x, because the kernel's arithmetic would become the limit before memory did. It became the limit sooner than that.

The whole gap is inside the matmuls. Everything else is where it was: the other kernels take 0.50 to 0.55 ms and the cost outside the kernels is 0.78 to 0.81 ms at every precision. One cached decode step at 16 positions (`pnpm bench --mode breakdown --matmul blocked --matvec split --others fast --precision ...`), GPU milliseconds:

| | fp32 | fp16 | int8 | int8-mixed |
| --- | ---: | ---: | ---: | ---: |
| Output head matmul, 768 to 50257 (1 dispatch) | 0.598 | 0.377 | 0.395 | 0.373 |
| MLP matmul 2, 3072 to 768 (12) | 0.532 | 0.331 | 0.262 | 0.262 |
| MLP matmul 1, 768 to 3072 (12) | 0.529 | 0.319 | 0.244 | 0.243 |
| QKV projection matmul, 768 to 2304 (12) | 0.408 | 0.247 | 0.195 | 0.194 |
| Attention output matmul, 768 to 768 (12) | 0.168 | 0.122 | 0.105 | 0.104 |
| **All matmuls** | **2.24** | **1.40** | **1.20** | **1.18** |
| Bytes of weights the matmuls read | 494 MB | 247 MB | 124 MB | 162 MB |
| **Achieved read bandwidth** | **221 GB/s** | **177 GB/s** | **103 GB/s** | **138 GB/s** |
| Weights processed per second | 55 billion | 88 billion | 103 billion | 105 billion |
| Layernorm, attention, and the other kernels | 0.55 | 0.52 | 0.50 | 0.51 |
| Between and around the kernels | 0.78 | 0.81 | 0.78 | 0.80 |
| **One token in generation** | **3.57** | **2.72** | **2.49** | **2.48** |

Three things explain the gap:

- **The matmuls were 63% of the step, so even a perfect result is capped.** That was already in the prediction: 1.46x and 1.89x, not 2x and 4x.
- **Halving the bytes took 0.84 ms off the matmuls, not 1.12, and halving them again took off another 0.19, not 0.56.** A matmul has two costs: getting the bytes, and doing a conversion to fp32, a multiply, and an add for each of 123.5 million weights. At fp32 the first dominates and the kernels read at 221 GB/s, 87% of the 252 GB/s peak. At fp16 they read at 177 GB/s and at int8 at 103 GB/s: memory could deliver far more than the kernels ask for, so the limit is now the per-weight work. That work runs at 88 billion weights per second with fp16 and 103 billion with int8. Stage 3b guessed the ceiling at 177 billion from the `split` kernel's many-row speed, which was too high for one row.
- **Unpacking int8 costs more than converting fp16.** The output head shows it directly: with int8 it reads half the bytes of fp16 and is slower, 0.395 ms against 0.377. In the block matrices int8 still wins, 0.81 ms against 1.02 for the four of them together, but by 21% for half the bytes.

So the claim holds as far as "fewer bytes, faster decode" and fails at "big": **1.31x for half the bytes and 1.42x for a quarter**. At int8 the matmuls are 48% of a step, the other kernels 20%, and the fixed cost outside the kernels 31%. What would move decode further is no longer fewer bytes. It is cheaper per-weight work in the one-row kernel (the int8 unpack first) and fewer dispatches. Neither is done here.

### Prefill

One pass over a prompt with the cache, milliseconds, median of 5 (`pnpm bench --mode prefill --configs kv-cache+blocked+fast+fp32,...`). The order of the configurations was then reversed in a second run, and no cell moved by more than 0.2 ms.

| Prompt tokens | fp32 | fp16 | int8 | int8-mixed |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8.1 | 7.5 | 8.0 | 7.9 |
| 32 | 8.4 | 7.8 | 8.4 | 8.4 |
| 128 | 13.2 | 11.1 | 13.2 | 13.2 |
| 256 | 22.5 | 17.4 | 23.2 | 23.3 |
| 512 | 43.9 | 34.1 | 45.6 | 45.6 |
| 1000 | 90.9 | 73.8 | 96.2 | 96.1 |

Stage 3b expected little or no gain, since prefill is limited by arithmetic and the arithmetic is still fp32. That was wrong for fp16, which is **1.23x faster at 1000 tokens and 1.29x at 256 to 512**: the four block matmuls take 50.8 ms of GPU time instead of 67.4. It was right for int8, which is **6% slower**: the same matmuls take 73.1 ms. I did not measure why fp16 helps. The likely reason is that the blocked kernel loads every weight once for each group of 4 rows, 250 times over in a 1000-token prefill, so the loads mostly come from cache and half-width weights mean half as many bytes moved per load; int8 moves fewer still but pays for the unpack on every one of those loads.

### Quality

Measured over four passages written for this project and not seen by the model (plain exposition, dialogue, Python code, a news-style report): 1,114 tokens, 1,110 positions where a next token is predicted (`python/dump_quality.py`, `pnpm bench --mode quality`). Each passage is one forward pass. "fp32 engine" is this engine at fp32; "PyTorch" is fp32 PyTorch.

| | fp32 | fp16 | int8 | int8-mixed | int8-tensor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Perplexity | 20.351 | 20.355 | 20.722 | 20.327 | 23.832 |
| Perplexity, PyTorch with the same weights | 20.351 | 20.355 | 20.722 | 20.327 | 23.832 |
| Top-1 the same as the fp32 engine | | 99.82% | 85.59% | 98.02% | 79.28% |
| Top-1 the same as PyTorch | 99.91% | 99.73% | 85.68% | 98.11% | 79.37% |
| Top-1 the same as PyTorch with the same weights | 99.91% | 100% | 100% | 100% | 100% |
| Largest logit error, against the fp32 engine | | 4.27 | 73.1 | 68.4 | 365 |
| Mean logit error, against the fp32 engine | | 0.029 | 1.43 | 1.34 | 13.6 |
| Largest logit error, against PyTorch | 0.012 | 4.26 | 73.1 | 68.3 | 365 |
| Mean logit error, against PyTorch | 0.00013 | 0.029 | 1.43 | 1.34 | 13.6 |
| Mean logit error with each position's common shift removed | | 0.006 | 0.25 | 0.054 | 0.62 |
| Largest, with the common shift removed | | 0.23 | 4.5 | 3.8 | 27.9 |

How to read it:

- **fp16 is fp32 for practical purposes.** Two positions in 1,110 pick a different token and perplexity moves in the fourth digit. Greedy generation followed fp32 for all 200 tokens on four of five prompts and left it at token 18 on the fifth; a single near-tie is enough, and after it the two runs are different texts.
- **int8 with a scale per row changes one prediction in seven** (85.6% agreement) and perplexity rises 1.8%. Greedy text leaves fp32's within the first 13 tokens on every prompt. The text is still fluent; it is a different continuation.
- **One scale per matrix is clearly worse**: 79.3% agreement and perplexity 23.8, 17% above fp32. A single scale has to cover the largest weight anywhere in the matrix, so a typical weight (the root mean square) is only 6 steps from zero. With a scale per row it is 36 steps from zero (medians over the 48 block matrices). That is the reason for the per-row scale, in numbers.
- **Raw logit error overstates the damage.** Most of it is every logit at a position moving by the same amount, which changes no probability. With that shift taken out, int8-mixed's mean error is 0.054 where int8's is 0.25.
- **The engine reproduces PyTorch's numbers** for the same weights: the same top-1 at every position at every quantized precision, and perplexities equal to four decimals. The 99.91% in the fp32 column is one position where two logits are nearly tied.

**Where int8 loses its accuracy.** `python/int8_scale_choices.py` quantizes parts of the model separately in PyTorch, over the same 1,110 positions:

| What is int8 | Perplexity | Top-1 the same as fp32 |
| --- | ---: | ---: |
| Nothing (fp32) | 20.351 | 100% |
| Everything, a scale per row (`int8`) | 20.722 | 85.7% |
| Only the 48 block matrices | 20.323 | **98.3%** |
| Only the token table | 20.751 | **85.5%** |
| Only the token table as the embedding lookup | 20.348 | 99.6% |
| Only the token table as the output head | 20.756 | 85.5% |
| The block matrices, with the table in fp16 (`int8-mixed`) | 20.327 | 98.1% |

Almost all of the loss is the output head. It is not that the table is harder to fit into 8 bits: a typical weight is 34 steps from zero in its rows, about the same as in the block matrices. The head turns the final hidden state into 50,257 logits, one table row each, so each logit gets its own error, and picking the next token is a comparison between logits. Errors in the block matrices mostly move all logits together. `int8-mixed` is the practical answer: 166 MB instead of 128, the same decode speed as int8 within noise (the fp16 head is slightly faster than the int8 one), and 98% agreement instead of 86%.

### Said aloud

"Decoding one token reads every weight once, about half a gigabyte, and the GPU was already reading that at 87% of the fastest it can read memory. So I stored the weights smaller. In fp16 the model is half the size and decode goes from 279 to 366 tokens a second, 1.31 times as fast, and the output is the same as fp32 at 99.8% of positions. In int8 the model is a quarter of the size and decode reaches 397 tokens a second, 1.42 times as fast. That is far less than four times, for two reasons. The matmuls were only 63% of a token's time to begin with. And once the weights are small, the kernel is no longer waiting for memory; it is busy turning each stored weight back into a float and multiplying it, 123 million times per token, and unpacking a byte costs more than widening a half-float. Quality is the other half of the trade. int8 with one scale per row changes one next-token prediction in seven, and nearly all of that damage comes from one tensor, the token table used as the output head. Keeping just that table in fp16 gives the same speed with 98% agreement. The check behind all of this is that each quantized engine is compared with PyTorch running byte-identical quantized weights, so quantization error cannot hide a kernel bug."

### What this leaves

At int8 a cached token costs 2.49 ms: 1.20 ms of matmuls that are now limited by per-weight arithmetic, 0.50 ms of other kernels, and 0.78 ms outside the kernels. The two things that would move it are a cheaper int8 load in the one-row kernel (untried options: a snorm unpack builtin, or reading the weights through an 8-bit texture format) and fewer dispatches per token. Both are outside this stage.

All raw timings, profiles, the quality report, and the session log for this section are committed in `docs/stage4/`.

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

`shader-f16`, `timestamp-query`, and `subgroups` are all available. A device only gets a limit above the default if it asks for it: the engine requests the adapter's `maxBufferSize` and `maxStorageBufferBindingSize` because the token embedding table alone is 154 MB, over the 128 MB default binding limit, and since stage 3 it requests 1,024 invocations per workgroup and 32,768 bytes of workgroup storage for the tiled matmul. Everything else is still at its default.
