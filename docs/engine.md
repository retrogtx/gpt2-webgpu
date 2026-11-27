# How the engine is built

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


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
    generate.ts             token-by-token generation loop; follows option changes between tokens
    sample.ts               greedy, temperature, top-k (on the CPU, from the read-back logits)
  compare/                  reference loading and the per-tensor comparison
  bench/                    kernel-level measurements and the kernels that exist only for them
    bandwidth.ts            bytes of weights a token reads, and the measured and quoted peaks
  pages/                    demo page, comparison page, benchmark page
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
| `softmax_parallel` | the same as `softmax`, over each row's own visible scores (the masked ones are written as zeros) | 64 per row, each taking a slice |
| `attention_scores_blocked` | the same as both scores kernels, for many rows | one per 4 queries x 4 keys |
| `attention_mix_blocked` | the same as both mix kernels, for many rows | one per 4 rows x 4 outputs |
| `attention_mix_split` | the same as both mix kernels, for one row | 64 per 4 outputs, each summing a slice of the positions |

A block is: `layernorm -> matmul (QKV) -> attention_scores -> softmax -> attention_mix -> matmul (output projection) -> add -> layernorm -> matmul -> gelu -> matmul -> add`. A forward pass is 147 dispatches encoded into one command buffer and submitted once; it resolves when the last position's logits have been read back.

Scratch buffers are allocated once at the model's 1024-token capacity and reused by every block and every pass. Only the sequence length inside each kernel's uniform params changes from token to token, so the per-token JavaScript cost is small and the baseline measures the kernels.

**The KV cache** is a second plan over the same kernels. Each layer gets a cache buffer with one row per position holding that position's key and value. `engine.extend(newTokens)` runs only the new rows: it projects them to Q, K, V, appends their K and V to the cache, and attends from the new rows' queries over everything cached. The first call after `engine.reset()` is the prefill over the whole prompt; each later call passes one token. Everything outside attention (layernorm, the four matmuls, GELU, the residual adds, the output head) is the same kernel as in the full pass, run on one row instead of all of them. The full pass, `engine.forward(tokens)`, is unchanged and still the default.

**Runtime switches** (`EngineOptions` in `src/engine/engine.ts`):

- `matmul` and `matvec` pick the matmul kernel for passes over many rows (prefill, and every pass without the KV cache) and for passes over exactly one row (a decode step with the cache). Both take a name from the `MATMUL_KERNELS` table in `src/engine/matmul.ts`: `naive`, `tiled`, `blocked`, `split`, or `split-transposed`. Every kernel has the same bindings and is correct for any number of rows, so any name works in either place; [stage 3](stage3.md) is about which is fast where. A new kernel is a new WGSL file and one more entry.
- `logits: "all" | "last"`. `"all"` is the baseline: logits for every position, as a plain forward pass computes. `"last"` computes them for the final position only, the only row generation reads. It is here so that when the KV cache lands, the part of its speedup that comes merely from not computing unused logits can be told apart from the part that comes from caching.

- `others: "naive" | "fast"` picks the kernels that are not matmuls: layernorm and attention's scores, softmax, and mix. `"naive"` is the first eleven rows of the table above. `"fast"` uses the last five: layernorm and softmax shared by a workgroup per row, the mix shared the same way for one row and blocked for many, and the scores blocked for many rows (for one row the naive scores kernel is already one short loop per invocation, so it stays). See [stage 3b](stage3b.md).

- `kvCache: false | true`. Off, generation calls `forward` on the whole sequence for every token. On, it calls `extend` as described above.

- `precision: "fp32" | "fp16" | "int8" | "int8-mixed" | "int8-tensor"` is how the matmul weights are stored on the GPU. `"fp32"` is the checkpoint as it is. The others are quantized copies made in the browser when selected, read by the `blocked` and `split` kernels only; the arithmetic stays fp32. See [stage 4](stage4.md).

`engine.setOptions(options)` switches at runtime. The uniform buffers and bind groups for each set of options are built once and kept, so returning to a setting costs nothing.

**Switching between tokens.** `engine.setOptions(options, true)` keeps the KV cache's contents across the change. `generate` reads `engine.options` before every token, and `cacheSurvives(before, after)` decides whether the cache it has still applies: it does when the cache is on in both, the precision is the same (keys and values depend on the weights), and the many-row matmul is the same (that one is a choice, not a necessity: the prefill is the only pass that kernel runs in with the cache on, so a refill is how its change shows). Otherwise the next token is one prefill over the text so far. `engine.retainQuantized = true` keeps every precision's copy of the weights on the GPU, 869 MB in all, so a precision switch does not quantize anything; by default the copies a new precision does not use are freed. `generate` also takes `slideTo`, which keeps that many recent tokens when the 1,024-token context fills and goes on, and `profileEvery`, which times every kernel of one decode pass in N with GPU timestamp queries. The demo page uses all of these; see [the demo page](demo.md).

**Speculative decoding** ([stage 5](stage5.md)). Two engine calls serve it. `engine.extend(tokens, { everyRow: true })` runs a cached pass over several rows in which every step takes its one-row form, the form a one-token decode step uses, and the output head runs on every row; the result carries `rowLogits`, one array per row (at most 32 rows). In each one-row kernel a row's arithmetic depends only on that row's inputs and position, so row r of such a pass has the same logits, bit for bit, as row r in a pass of its own; `pnpm compare` checks exactly that. `engine.rollback(length)` shortens the cache to a length it already holds; the rows past it are overwritten by the next pass. `generate` takes `speculation: { drafter, settings }`: before each decode pass it asks the drafter for a draft, checks it with one `everyRow` pass, samples row by row from the same random stream as without drafting, keeps the draft tokens that equal the sampled ones, emits its own token at the first that does not, and rolls back. A draft stops one row short of the last position of the context, so no token comes from a context that generation without drafting would already have slid. `src/engine/speculate.ts` holds the `Drafter` interface, the n-gram drafter, the draft-length policy, and `replay`, which computes the passes of a run from its tokens alone.
