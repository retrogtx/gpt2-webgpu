# Stage 3: matmul kernels for prefill and for decode

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


![Four panels: each matmul kernel's multiply-adds per second with 1,024 rows, each kernel's weight bytes read per second with one row against the measured read peak, prefill tokens per second against prompt length, and decode tokens per second against sequence length](stage3/kernels.png)

A matmul in prefill and a matmul in decode are the same formula and two different problems. In prefill the input has one row per prompt token, so every weight is used once per row and the work is arithmetic. In a cached decode step the input has one row, so every weight is used once and the work is reading 494 MB of weights. One kernel does not win both. This stage adds a kernel for each, measures them apart, and measures how fast this GPU can read memory at all.

**Result.** A 1000-token prefill goes from 570 ms to 171 ms (3.3x) with the `blocked` kernel. A cached decode step goes from 24.7 ms to 7.8 ms, 40 to 129 tokens/sec (3.2x), with the `split` kernel. Each kernel does little in the other's place: `split` leaves prefill at 578 ms, and `blocked` alone takes decode only to 77 tokens/sec.

Conditions for every number in this section:

- **Hardware:** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1.
- **Power:** on AC power, Low Power Mode off, read with `pmset` before and after every run. Everything here and the re-measured stage 2 tables come from one session, 2026-11-27.
- **Browser:** Chrome 158.0.8127.37 headless, WebGPU adapter `apple / metal-3`, fp32.
- **Kernel-level timing:** GPU time of a single dispatch from timestamp queries (Chrome started with `--enable-webgpu-developer-features` so they are not rounded), median of the timed repetitions. Every case's output is checked against an fp64 result; the largest error over all cases is 1.1e-6.
- **End-to-end timing:** as in stage 2, wall-clock around each pass until the logits readback has resolved, after an untimed warm-up. 3 runs for decode, 5 repetitions for prefill, medians.

## The kernels

Both options take any of these names. `matmul` is used when a pass has many rows, `matvec` when it has exactly one.

| Name | How it works | Memory |
| --- | --- | --- |
| `naive` | One invocation per output element, walking the whole inner dimension: 2 loads from the buffers for each multiply-add. | none |
| `tiled` | The classic tiled matmul. A workgroup of 32 x 32 invocations copies a 32 x 128 piece of the input and a 128 x 32 piece of the weights into workgroup storage, then every invocation reads its row and its column from there. Each value fetched from the big buffers is used 32 times. Uses all 32,768 bytes of workgroup storage and 1,024 invocations per workgroup, both above the WebGPU defaults, so the device requests those limits. | none |
| `blocked` | One invocation computes a 4 x 4 block of outputs (4 rows by 4 columns) and keeps all 16 sums in registers. Each loop step loads 8 `vec4`s for 64 multiply-adds. No workgroup storage, no barriers. | none |
| `split` | For one row. 64 invocations share each group of 4 outputs: each sums its own short slice of the inner dimension, leaves the partial sum in workgroup storage, and one of them adds the 64 partials. | none |
| `split-transposed` | The same, reading an (n, k) copy of each weight matrix in which every output's weights are contiguous. The copies are made on the GPU when the kernel is first selected and freed when no selected kernel needs them. | +339.7 MB |

The output head's table is stored (n, k) already, and every kernel reads it in place.

## Each kernel alone, many rows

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

## Each kernel alone, one row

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

## How fast this GPU can read memory

`pnpm bench --mode roofline` runs a kernel that does nothing but read: every invocation adds up one contiguous run of a large buffer and writes one number. Swept over buffer size, run length, and workgroup size, 12 repetitions each, median.

| Buffer | Best rate | At |
| ---: | ---: | --- |
| 64 MB | **252 GB/s** | 128-byte runs, workgroups of 256 |
| 256 MB | 248 GB/s | 128-byte runs, workgroups of 256 |
| 1 GB | 237 GB/s | 128-byte runs, workgroups of 64 |

**The measured peak is 252 GB/s.** Apple quotes 273 GB/s for the M4 Pro's memory, which this project has not verified; 252 is 92% of it. The output head with the `split` kernel reads at 255 GB/s, so the practical ceiling through WebGPU on this Mac is about 250 GB/s. This is the denominator for achieved bandwidth from here on.

The same sweep shows the one-row effect in isolation. With 256 MB and workgroups of 64, runs of 32 to 1,024 bytes per invocation read at 217 to 243 GB/s; 64 kB runs read at 148 GB/s, and 1 MB runs at 28 GB/s. Few invocations each walking a long run cannot use the memory system, whatever the kernel computes.

## End to end: prefill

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

## End to end: decode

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

## Why prefill and decode respond differently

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

## Where a cached token's time goes now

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
