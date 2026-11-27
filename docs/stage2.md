# Stage 2: what the KV cache changes

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


![Tokens per second and milliseconds per token against sequence length for the baseline, last-position logits, and the KV cache](stage2/kv-cache.png)

Without the cache the cost of a token grows with the sequence, because every token reruns all of it. With the cache a token costs nearly the same at length 1000 as at length 20.

Conditions for every number in this section, unless a line says otherwise:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on AC power, Low Power Mode off, read with `pmset` before and after each run. All three configurations were measured in one session, 2026-11-27, 3 runs each.
- **Browser:** Chrome 158.0.8127.37 headless, WebGPU adapter `apple / metal-3`.
- **Workload:** prompt `Hello, I'm a language model,` (8 tokens), greedy, fp32, naive matmul. Generated ids are checked against PyTorch's greedy output in the same run.
- **Timing:** wall-clock `performance.now()` around each token, from starting its pass to holding the sampled id after the logits readback (`mapAsync`). Shader compilation is excluded by an untimed warm-up.
- **Prefill and decode are separate.** Prefill is the first token, whose pass processes the whole prompt. Decode is every token after it.

The three configurations: **baseline** (no cache, logits for every position), **last** (no cache, logits for the last position only), and **KV cache** (which also computes only the last position's logits).

## Decode speed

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

## Prefill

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

## Where a cached token's time goes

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

## Achieved memory bandwidth

One cached decode step reads 494.6 MB of weights: every block's parameters once, the whole embedding table once for the output head, the final layernorm, and one row of position embeddings. It also reads the cached keys and values, 73.7 kB per cached position.

| Positions already in the cache | 16 | 100 | 250 | 500 | 980 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weights: MB per token x tokens/sec | 20.4 GB/s | 19.7 | 19.1 | 17.8 | 15.6 |
| Weights plus cached keys and values | 20.5 GB/s | 20.0 | 19.8 | 19.1 | 17.9 |

About 20 GB/s is 8% of the 252 GB/s this GPU was measured to read at (stage 3), and 7% of the 273 GB/s Apple quotes for the M4 Pro's memory, a figure not verified in this project. The kernels differ widely: the output head moves its 154 MB at about 189 GB/s, while the second MLP matmul moves 113 MB at about 11 GB/s. So cached decode with the naive matmul is far from bandwidth-bound; it is held back by the shape of the naive matmul when there is only one row.

## On battery in Low Power Mode

The Mac went back to battery partway through the session, so these were measured there, for the record. Same workload, 1000 new tokens, 3 runs each:

| | Decode tok/s over 16 | over 256 | over 1000 |
| --- | ---: | ---: | ---: |
| Last (no cache) | 32.9 | 7.82 | 2.05 |
| KV cache | 38.5 | 37.5 | 34.1 |

Low Power Mode costs the uncached path about a third of its speed (2.05 against 2.96 tokens/sec over 1000 tokens on AC) and the cached path almost nothing (34.1 against 34.5): a cached step's kernel time is the same 23 ms in both power states. The raw runs are in `docs/stage2/low-power/`.

All raw per-token timings and profiles for this section are committed in `docs/stage2/`.
