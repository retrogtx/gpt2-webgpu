# Compared with other engines

GPT-2 small on one Mac, the same weights and the same prompts, on this engine and on four others: llama.cpp, MLX, PyTorch, and transformers.js. This page reports what was measured, including every place this engine loses.

**The short version.** With 32-bit weights this engine decodes at 276 tokens/sec. That is 2.5 times transformers.js on the same WebGPU in the same Chrome (110), ahead of PyTorch on Metal (232), and behind the two native engines built for this hardware: llama.cpp on Metal (320) and MLX (334). The gap to those two grows as the weights get smaller, and the fastest way to run GPT-2 small on this machine is not a GPU at all: llama.cpp on the CPU with 8-bit weights reaches 872.

![Decode tokens per second and prefill time for every engine and precision](comparison/comparison.png)

## The numbers

MacBook Pro, Apple M4 Pro (8 performance and 4 efficiency cores, 16-core GPU, 24 GB), macOS 27.2.1, on AC power with Low Power Mode off, 2026-11-28. Medians of 10 runs, with the full range in brackets. Sorted by decode speed on the short prompt.

| Engine | Runs on | Weights | Decode, tokens/sec | First token, ms | Decode at 1,000 tokens of context, tokens/sec | Prefill of 1,000 tokens, ms | Prompt tokens/sec | Same tokens as PyTorch |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| llama.cpp | native, CPU | Q8_0 | 872 (742 to 887) | 6.03 | 483 (382 to 498) | 120 (118 to 128) | 8364 | 2 of 128; 6 of 16 |
| This engine, speculative decoding | browser, WebGPU | fp32 | 716 (681 to 725) | 8.39 | 246 (222 to 251) | 89.8 (89.6 to 91.0) | 11132 | all 128; all 16 |
| llama.cpp | native, CPU | F16 | 594 (551 to 603) | 8.42 | 390 (368 to 395) | 163 (152 to 186) | 6149 | all 128; all 16 |
| llama.cpp | native, Metal | Q8_0 | 574 (565 to 613) | 6.97 | 509 (504 to 534) | 49.2 (48.1 to 55.5) | 20329 | 2 of 128; 6 of 16 |
| MLX | native, Metal | fp16 | 507 (474 to 511) | 2.62 | 467 (460 to 478) | 51.8 (51.5 to 52.0) | 19294 | all 128; all 16 |
| llama.cpp | native, Metal | F16 | 471 (467 to 487) | 7.32 | 440 (418 to 456) | 48.0 (46.0 to 48.2) | 20835 | all 128; all 16 |
| This engine | browser, WebGPU | int8-mixed | 393 (390 to 399) | 8.32 | 338 (310 to 341) | 94.9 (94.3 to 95.4) | 10542 | all 128; all 16 |
| This engine | browser, WebGPU | fp16 | 365 (352 to 370) | 7.81 | 317 (257 to 325) | 72.5 (72.2 to 72.8) | 13797 | all 128; all 16 |
| llama.cpp | native, CPU | F32 | 345 (298 to 362) | 9.28 | 271 (247 to 273) | 160 (151 to 183) | 6253 | all 128; all 16 |
| MLX | native, Metal | fp32 | 334 (327 to 336) | 5.04 | 306 (302 to 310) | 61.6 (61.3 to 61.7) | 16239 | all 128; all 16 |
| llama.cpp | native, Metal | F32 | 320 (301 to 324) | 8.45 | 306 (290 to 312) | 51.3 (50.8 to 51.7) | 19502 | all 128; all 16 |
| PyTorch | native, Metal (MPS) | fp16 | 303 (297 to 307) | 5.54 | 277 (266 to 284) | 62.7 (62.2 to 63.3) | 15955 | all 128; all 16 |
| This engine | browser, WebGPU | fp32 | 276 (260 to 279) | 8.38 | 244 (227 to 246) | 89.5 (89.2 to 90.5) | 11172 | all 128; all 16 |
| transformers.js | browser, WASM on the CPU | fp32 | 233 (212 to 237) | 12.9 | 66.5 (62.3 to 74.8) | 1508 (1389 to 1687) | 663 | all 128; all 16 |
| PyTorch | native, Metal (MPS) | fp32 | 232 (227 to 234) | 6.44 | 198 (190 to 202) | 71.4 (71.1 to 71.8) | 14007 | all 128; all 16 |
| transformers.js | browser, WASM on the CPU | 8-bit | 176 (161 to 182) | 15.7 | 64.2 (59.9 to 71.0) | 1559 (1407 to 1647) | 641 | 0 of 128; 3 of 16 |
| PyTorch | native, CPU | fp32 | 148 (140 to 150) | 13.4 | 79.4 (75.2 to 84.0) | 239 (236 to 254) | 4185 | all 128; all 16 |
| transformers.js | browser, WebGPU | fp16 | 118 (116 to 120) | 10.7 | 75.1 (73.7 to 76.3) | 139 (137 to 141) | 7180 | 5 of 128; all 16 |
| transformers.js | browser, WebGPU | fp32 | 110 (107 to 112) | 11.6 | 78.8 (76.2 to 79.5) | 199 (191 to 207) | 5035 | all 128; all 16 |
| This engine, naive baseline | browser, WebGPU | fp32 | 15.1 (14.5 to 15.1) | 26.6 | 1.14 (1.09 to 1.15) | 847 (836 to 1019) | 1180 | all 128; all 16 |

The columns:

- **Decode** is the short prompt: 8 tokens in, 128 new tokens, the rate over every token after the first.
- **First token** is the time from handing the engine those 8 tokens to holding the first new one.
- **Decode at 1,000 tokens of context** is the long prompt: 1,000 tokens in, 16 new tokens, the rate over the 15 after the first.
- **Prefill of 1,000 tokens** is the time from handing the engine the long prompt to holding the first new token, and **prompt tokens/sec** is 1,000 divided by it.
- **Same tokens as PyTorch** counts how many new tokens, from the start, equal PyTorch's greedy continuation, for the short prompt and then the long one, in the worst of the 10 runs.

Two rows are not like for like. **Speculative decoding** is this engine at fp32 with one more idea on top, which no other engine here uses: it drafts tokens by copying from the text so far and checks a whole draft in one pass. It pays only where text repeats. The short prompt's greedy continuation is a loop ("I'm a language model. I'm a language model."), so it gains 2.6 times there; on the long prompt it gains nothing (246 against 244). **The naive baseline** is where this engine started: no KV cache, so every token reruns the whole text.

## Reading the results

Each reason below is marked **measured** when this repository holds the measurement, and **inferred** when it is the likeliest explanation and nothing here tested it.

### Where this engine wins

**Against transformers.js on WebGPU, the other engine on the same GPU through the same browser API.** Decode is 2.5 times as fast at 32 bits (276 against 110) and 3.1 times at 16 bits (365 against 118). At 1,000 tokens of context it is 3.1 times (244 against 79). Prefill is 2.2 times as fast (89.5 ms against 199).

- Inferred: ONNX Runtime Web runs the model as a general graph of small operators, each its own GPU pass with its own bookkeeping, where this engine runs 159 passes written for this one model. Nothing here profiled ONNX Runtime.
- Inferred: its decode falls by 28% from short context to long (110 to 79) where this engine's falls by 12% (276 to 244). That fits a KV cache handed back as new tensors every token, so the cost grows with the context; this engine appends one row in place.
- Measured: transformers.js decodes the short prompt twice as fast on WASM threads as on WebGPU (233 against 110). Inferred: for a model this small, getting work to and from the GPU costs it more than the arithmetic does.

**Against PyTorch on Metal.** Decode is 19% faster at 32 bits (276 against 232) and 20% faster at 16 bits (365 against 303). Inferred: per token, PyTorch pays Python and its operator dispatch for a few hundred small operations.

**Against PyTorch on the CPU.** Decode is 1.9 times as fast and prefill 2.7 times.

### Where it loses

**Against llama.cpp on Metal.** Decode is 14% behind at 32 bits (276 against 320), 22% behind at 16 bits (365 against 471), and 32% behind at 8 bits (393 against 574). Prefill takes 1.7 times as long (89.5 ms against 51.3).

**Against MLX.** Decode is 17% behind at 32 bits (276 against 334) and 28% behind at 16 bits (365 against 507). Prefill takes 1.5 times as long (89.5 ms against 61.6). MLX also has the shortest time to a first token, 2.6 to 5.0 ms against this engine's 8.

**Against PyTorch on Metal, for prefill only.** 89.5 ms against 71.4 at 32 bits, and 72.5 against 62.7 at 16 bits.

**Against llama.cpp on the CPU, for decode.** 20% behind at 32 bits (276 against 345), 39% behind at 16 bits (365 against 594), and less than half its speed at 8 bits (393 against 872). The CPU does lose on prefill, where the GPU engines have many rows to work on at once: 160 ms against this engine's 89.5.

The likely reasons, in the order they matter:

1. **A fixed cost per token that the kernels cannot remove.** Measured, in [stage3b.md](stage3b.md) and [stage4.md](stage4.md): 0.79 ms of every decode step is outside the kernels. It is the 159 separate GPU passes, their submission, reading the logits back, and picking the token in JavaScript. That is 22% of a 32-bit step and 31% of an 8-bit one, and it does not shrink with the weights. For scale, llama.cpp on the CPU with 8-bit weights produces a whole token in 1.15 ms. Inferred: a native engine pays much less of this, because its GPU commands do not cross from a page to the browser's GPU process and back for every token.
2. **Smaller weights help this engine less.** Measured here: going from 32-bit to 16-bit weights makes this engine 1.32 times as fast and 8-bit 1.42 times. The same steps make llama.cpp on Metal 1.47 and 1.79 times as fast, MLX 1.52 times, and llama.cpp on the CPU 1.72 and 2.53 times. Measured, in [stage4.md](stage4.md): once the weights are small, this engine's matmul is held back by turning each stored weight into a 32-bit float inside the shader, not by reading it. Inferred: the native engines have kernels that work on the small types directly.
3. **Prefill kernels.** Inferred: Metal's own matrix kernels, which llama.cpp, MLX, and PyTorch use in one form or another, beat a blocked matmul written in WGSL. Nothing here measured their kernels.
4. **The model is small enough for a CPU.** Inferred: 124 million weights fit comfortably in what eight performance cores can read per token, and a CPU engine has no GPU round trip. A larger model would move the balance toward the GPU engines; this page measured only GPT-2 small.

One candidate on this engine's side follows from reason 1: fewer, larger GPU passes per token. It was not tried or measured for this comparison.

## How it was measured

**Same work.** Every engine gets token ids, not text, so no tokenizer is inside any clock. Decoding is greedy. The KV cache is on everywhere except the naive row. The two prompts are in [comparison/workload.json](comparison/workload.json): the 8-token benchmark sentence with 128 new tokens, and a 1,000-token prompt (the four passages of `python/dump_quality.py` joined, cut at 1,000 tokens) with 16 new tokens, which fills GPT-2's 1,024-token context.

**Same output.** The file also holds PyTorch's greedy continuation of each prompt at fp32 on the CPU, and every run of every engine is compared with it token by token. Every 32-bit configuration reproduced all 128 and all 16 tokens in all 10 runs. So did every 16-bit configuration except transformers.js on WebGPU, which leaves PyTorch's text after 5 tokens of the short prompt. The 8-bit configurations differ more: llama.cpp's Q8_0 agrees for 2 and 6 tokens, transformers.js's 8-bit model for 0 and 3, and this engine's int8-mixed for all of them. These counts stop at the first token that differs, and after one different token the texts are no longer comparable, so they say where a quantized model first departs, not how often it is wrong. The three 8-bit schemes are also different arithmetic: [stage4.md](stage4.md) measures this engine's against the 32-bit model position by position.

**Same conditions.** AC power, Low Power Mode off. Before each configuration the harness requires at least 80% of all CPU cores idle over one second and no other process above half a core, and waits until that holds. Two things were exempt from the second rule: the macOS window server, and the desktop app this session was driven from, which stayed open and used a fifth to a half of one core throughout. After each configuration it checks again, and runs the configuration again if another process was busy; that happened twice in this session, both times a macOS background service. The idle reading before each configuration was 84% to 93%.

**Interleaved.** Five rounds. In each round every configuration ran once, in the same order, each in a fresh process: load the model, generate from each prompt once untimed, then twice with the clock running. That gives 10 timed runs per configuration and prompt, spread over the 15 minutes the session took, so slow drift in the machine falls on every engine alike.

**What the clock covers.** For every engine it starts when the engine is handed the prompt's token ids and is read as each new token id arrives, so the engine's own work, any readback from the GPU, and choosing the token are all inside it.

| Engine | Where the clock is | What it includes besides the model |
| --- | --- | --- |
| This engine | `performance.now()` in the page, around its `generate()` | logits readback from the GPU, argmax in JavaScript |
| transformers.js | `performance.now()` in the same page, from `model.generate()` to each call of its streamer | its logits handling and stopping checks |
| llama.cpp | `performance.now()` in Node, from sending the request to `llama-server` to each streamed token | one HTTP request on loopback, its sampler chain at temperature 0 |
| PyTorch | `time.perf_counter()` around a loop over the model, each pass ending at `int()` of the argmax | the readback that waits for the device |
| MLX | the same loop, ending at `.item()` of the argmax | the evaluation that waits for the device |

llama.cpp also reports its own timings, and both were recorded. Its decode rate agrees with the wall-clock one to three digits. Its prompt time is about 3 ms shorter than the wall-clock time to the first token, which also holds the request and the first sampling step. The table above uses the wall-clock figures, so llama.cpp's prefill is overstated by that much.

| llama.cpp | Decode: measured here | Decode: its own timing | Prefill of 1,000 tokens: measured here, ms | Its own timing, ms |
| --- | ---: | ---: | ---: | ---: |
| native, Metal, F32 | 320 | 320 | 51.3 | 48.3 |
| native, CPU, F32 | 345 | 345 | 160 | 153 |
| native, Metal, F16 | 471 | 471 | 48.0 | 45.0 |
| native, CPU, F16 | 594 | 594 | 163 | 157 |
| native, Metal, Q8_0 | 574 | 574 | 49.2 | 46.5 |
| native, CPU, Q8_0 | 872 | 872 | 120 | 116 |

## What each engine is, and how it was set up

| Engine | What it is | Configuration |
| --- | --- | --- |
| This engine | TypeScript and hand-written WGSL in headless Chrome 158.0.8127.37, WebGPU on Metal | every optimization on: KV cache, blocked matmul for the prompt, split matmul per token, fast layernorm and attention; weights at fp32, fp16, or int8-mixed |
| transformers.js 4.3.2 | JavaScript on ONNX Runtime Web 1.31.0-dev.20260914, in the same Chrome | `model.generate()` on `onnx-community/gpt2-ONNX` (revision `1975fb9`): WebGPU with `model.onnx` and `model_fp16.onnx`; WASM with 4 threads, its default, with `model.onnx` and `model_quantized.onnx` |
| llama.cpp build 12818 (`a38695013`) | C++, the project's own release binary for Apple silicon | `llama-server` with GGUF files converted from the same checkpoint at F32, F16, Q8_0. Metal: `-ngl 99`. CPU: `--device none -ngl 0`, 8 threads (its default, the number of performance cores), with Accelerate as its BLAS backend |
| PyTorch 2.15.0 | Python 3.14.7, transformers 5.24.1 | a loop over `GPT2LMHeadModel` with its cache in inference mode, not `model.generate()`. MPS at fp32 and fp16; CPU at fp32 with 8 threads, its default |
| MLX 0.32.5 | Apple's array framework on Metal, with mlx-lm 0.32.2 | the same loop over mlx-lm's GPT-2 with its cache, at fp32 and fp16 |

llama.cpp's converter in this build stops on the twelve tensors in the checkpoint that hold each layer's causal mask and are not weights. `python/versus_gguf.py` gives it a copy of the checkpoint without them; every weight passes through unchanged, and the result reproduces PyTorch's tokens.

Each engine ran at its defaults after the alternatives below were tried, two runs each, in the same session. The raw runs are in [comparison/settings/](comparison/settings).

| Setting tried | Result | Kept |
| --- | --- | --- |
| llama.cpp CPU threads: 4, 6, 8, 12 | 8-bit decode 776, 854, 775, 331 tokens/sec; 12 threads, which adds the efficiency cores, is far slower at every precision | the default, 8, which reached 872 in the main session |
| llama.cpp prompt batch: 512 or one batch of 2,048 | Metal prefill 51.9 ms against 52.1 at F32, and the same at the other precisions | one batch |
| PyTorch CPU threads: 1, 4, 8 | short-prompt decode 166, 152, 141 tokens/sec; prefill 482, 268, 260 ms | the default, 8; one thread decodes the short prompt 18% faster and takes almost twice as long on the prompt |
| transformers.js WASM threads: 4 or 8 | decode 203 against 187 tokens/sec at fp32 | the default, 4 |

## What this does not show

- One machine and one small model. Per-token overhead matters far more for GPT-2 small than for a model a hundred times its size, and the order of these engines would not carry over.
- One request at a time. No batching, and no measure of memory or of how long each engine takes to load.
- Greedy decoding only, on two prompts.
- The 8-bit rows are three different quantization schemes with different accuracy.
- Every engine but this one was run as its users would run it, at its defaults; none was tuned beyond the settings listed above, and this engine was not changed for the comparison.

## In the demo video

The [demo video](video/demo.mp4) ends with a 15-second card of the decode rates above at 32 bits: all eight like-for-like configurations, fastest first, drawn from `comparison/results.json` by `pnpm versus:video`. It shows 32 bits because that is the one precision every engine was measured at. It is also the precision at which this engine is closest to llama.cpp and MLX, and the card says that they lead by more with smaller weights. The script checks each sentence on the card against the results before it draws anything, and every number and name on the card is read from the file.

The tour before the card shows lower numbers for this engine: 206 tokens/sec at 32 bits, where the card says 276. They are different measurements. The tour's numbers were taken live while it played, in a visible window that was being recorded, on a 413-token prompt sampled at temperature 1.0. The card's are from the benchmark on this page: headless, an 8-token prompt, greedy decoding, the median of 10 runs.

## Run it yourself

```sh
pnpm fetch-weights            # if you have not already
pnpm versus:setup             # llama.cpp, transformers.js, the ONNX and GGUF models, into engines/ (about 3 GB with what MLX converts)
pnpm versus                   # every configuration, five rounds: about 15 minutes on a quiet machine
pnpm versus --engine llama.cpp   # one engine: ours, transformers.js, llama.cpp, pytorch, mlx
pnpm versus:chart             # redraws comparison/comparison.svg and .png, prints the tables above
pnpm versus:video             # puts the 32-bit decode rates on a card at the end of renders/demo.mp4 (needs a take from pnpm record)
```

`pnpm versus` needs macOS on Apple silicon, Google Chrome, and uv. It writes every run to [comparison/results.json](comparison/results.json): each token's arrival time, how many tokens matched PyTorch's, the engine's own timings where it gives them, and the machine's power state and idle CPU just before. It refuses to measure on battery, in Low Power Mode, or on a busy machine unless you pass `--any-conditions`. `uv run versus_torch.py --workload` in `python/` rebuilds the workload file.
