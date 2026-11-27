# Stage 1 baseline numbers (on battery)

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.


These were measured before the Mac was on AC power, and are kept for the record. For comparisons, use the tables in [stage 2](stage2.md), where all configurations share one session and power state. `pnpm bench --logits last` from that time is now `pnpm bench --config last`.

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
