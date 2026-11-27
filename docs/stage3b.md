# Stage 3b: layernorm and attention kernels that share each row

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


![Where one cached decode step's time goes with the naive and the fast layernorm and attention kernels, and prefill and decode speed end to end with each](stage3b/others.png)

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

## The kernels

| Kernel | Replaces | What changed |
| --- | --- | --- |
| `layernorm_parallel` | `layernorm`: one invocation walks a 768-wide row three times | A workgroup of 64 shares the row. Each invocation sums its 12 elements, one of them combines the 64 partial sums into the mean, the same again for the variance, then each writes its 12 outputs. |
| `softmax_parallel` | `softmax`: one invocation walks a row of up to 1,024 scores three times | The same shape: slice maximum, combined maximum, slice sum of exponentials, combined sum, divide. |
| `attention_mix_split`, one row | the mix: one invocation per output walks every cached position | 64 invocations share each group of 4 outputs and each sums a slice of the positions. 4 adjacent outputs are one `vec4` of a value row, so each probability loaded is used 4 times. |
| `attention_mix_blocked`, many rows | the mix | With many rows the mix is a matrix product, probabilities times values, so it is blocked like the blocked matmul: 4 rows by 4 outputs per invocation, 16 sums in registers. It also stops at the block's own position, since the probabilities after it are exactly zero. |
| `attention_scores_blocked`, many rows | the scores: one invocation per (query, key) pair | Also a matrix product, queries times keys: 4 queries by 4 keys per invocation, 8 `vec4` loads for 64 multiply-adds. Blocks that lie wholly after their queries are not computed. |

For one row the naive scores kernel stays. It is already one invocation per cached key with a 64-step loop, and the breakdown below shows it was never slow.

## Each kernel, before and after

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

## End to end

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

## Where a cached token's time goes now, and what quantization can gain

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

Stage 4 measured it: 1.31x from fp16 and 1.42x from int8 at short context, with the reasons for the gap in [stage 4](stage4.md).

All raw timings and profiles for this section are committed in `docs/stage3b/`.
