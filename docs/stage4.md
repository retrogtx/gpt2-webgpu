# Stage 4: weights stored as fp16 and int8

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


![Where one cached decode step's time goes with fp32, fp16, and int8 weights, decode speed across the context, and memory, speed, and quality side by side](stage4/precision.png)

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

## What was built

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

## Checking the quantized modes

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

## Decode: predicted against measured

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

## Prefill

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

## Quality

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

## Said aloud

"Decoding one token reads every weight once, about half a gigabyte, and the GPU was already reading that at 87% of the fastest it can read memory. So I stored the weights smaller. In fp16 the model is half the size and decode goes from 279 to 366 tokens a second, 1.31 times as fast, and the output is the same as fp32 at 99.8% of positions. In int8 the model is a quarter of the size and decode reaches 397 tokens a second, 1.42 times as fast. That is far less than four times, for two reasons. The matmuls were only 63% of a token's time to begin with. And once the weights are small, the kernel is no longer waiting for memory; it is busy turning each stored weight back into a float and multiplying it, 123 million times per token, and unpacking a byte costs more than widening a half-float. Quality is the other half of the trade. int8 with one scale per row changes one next-token prediction in seven, and nearly all of that damage comes from one tensor, the token table used as the output head. Keeping just that table in fp16 gives the same speed with 98% agreement. The check behind all of this is that each quantized engine is compared with PyTorch running byte-identical quantized weights, so quantization error cannot hide a kernel bug."

## What this leaves

At int8 a cached token costs 2.49 ms: 1.20 ms of matmuls that are now limited by per-weight arithmetic, 0.50 ms of other kernels, and 0.78 ms outside the kernels. The two things that would move it are a cheaper int8 load in the one-row kernel (untried options: a snorm unpack builtin, or reading the weights through an 8-bit texture format) and fewer dispatches per token. Both are outside this stage.

All raw timings, profiles, the quality report, and the session log for this section are committed in `docs/stage4/`.
