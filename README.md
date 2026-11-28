# gpt2-webgpu

A from-scratch inference engine for GPT-2 small (124 million parameters, 12 layers) in TypeScript and WebGPU. It loads the original trained weights and runs them on your own GPU in the browser. Every piece of math is a hand-written WGSL compute shader: no ONNX Runtime, transformers.js, or TensorFlow.js.

It starts from a deliberately naive baseline and adds one optimization at a time. Each is a runtime switch beside the baseline, each was checked against PyTorch before it was timed, and each was measured against a prediction made before it was built. The demo page lets you flip them while text is streaming.

[![A silent clip from the demo video: the naive baseline crawling, the KV cache switched on and the text taking off, the tokens-per-second number climbing, speculative decoding on repeating code, and the end card](docs/video/preview.gif)](docs/video/demo.mp4?raw=true)

**[Download the 103-second demo, with sound (26 MB)](docs/video/demo.mp4?raw=true)** · **[The whole project explained](EXPLAINED.md)** · [Run it yourself](#run-it)

The clip is cut from that video: a straight recording of the demo page playing its guided tour on a quiet machine on AC power, followed by a 15-second card that sets this engine beside [four others](#compared-with-other-engines). GitHub does not play a video stored in a repository, so the link downloads the file. `pnpm dev`, then **Play the tour**, plays the same story on your own GPU. The demo is a local page: it runs on your machine and is not hosted anywhere.

[EXPLAINED.md](EXPLAINED.md) is the place to start if GPU kernels are new to you: what the model does for each token, why each of the five steps worked, and what did not go as predicted. This README is the reference: the results, how they were measured, and how to run everything.

## The result

On a MacBook Pro with an Apple M4 Pro (16-core GPU, 24 GB) in Chrome 158:

| | Naive baseline | Everything on, fp32 | Everything on, int8-mixed |
| --- | ---: | ---: | ---: |
| Decode, first 16 tokens | 33.9 tokens/sec | 279 (8.2x) | 401 (11.8x) |
| Decode, averaged over 1,000 tokens | 2.15 tokens/sec | 259 (120x) | 360 (167x) |
| One token near the end of the 1,024-token context | 946 ms | 4.07 ms | 2.97 ms |
| Prefill, a 1,000-token prompt | 801 ms | 90.9 ms (8.8x) | 96.1 ms (73.8 ms with fp16) |
| Weights on the GPU | 498 MB | 498 MB | 166 MB |
| Next token the same as fp32's | | | 98.0% of positions |
| Decode with speculative decoding, code that repeats its own shape (256 tokens) | | 584 (2.05x over the 284 without it) | 665 (1.68x over 397) |
| Decode with speculative decoding, ordinary prose (256 tokens) | | 274 (1.02x over 270) | 376 (0.99x over 378) |

**A 1,000-token generation went from 2 tokens a second to 259 with the weights untouched, and to 360 with them stored in a third of the memory.** At fp32 the output is the same as PyTorch's: 123 of 123 intermediate tensors within tolerance on two prompts, and 64 of 64 greedy tokens.

With everything on at fp32, the matmuls read 494 MB of weights for every token at 221 GB/s, 87% of the 252 GB/s this GPU was measured to read at. That is the sense in which decode is now memory-bound, and it is why stage 4 stores the weights smaller.

Speculative decoding, the last stage, changes the number of passes and not the text: the output is the same tokens with it on and off, greedy or seeded. It is worth 1.3x to 3.2x where the text repeats itself, depending on how exactly it repeats, and nothing on ordinary prose; [when it pays](#speculative-decoding-when-it-pays) is below.

The baseline and the fp32 column come from different measuring sessions on the same day, which differed by about 5% on identical settings; each stage's own section compares within one session.

## Stage by stage

| Stage | What changed | Gain on this Mac | Mechanism |
| --- | --- | --- | --- |
| 0, 1 | The naive baseline: fp32, one GPU thread per matmul output, no cache, so every token reruns the whole text. Checked tensor by tensor against PyTorch. | 33.9 tokens/sec at the start of a text, 2.15 averaged over 1,000 tokens. | None yet. It is the thing to beat, and it stays in the build as the default. |
| [2](docs/stage2.md) | The KV cache, and logits for the last position only. | One token at sequence length 1,008: 946 ms to 33.4 ms (28x). At length 24: 1.3x. | A new token runs one row through the model and attends over stored keys and values, where the baseline reruns every row. 21x of the 28x is the cache; the rest is not computing logits nobody reads. |
| [3](docs/stage3.md) | Two matmul kernels: `blocked` for many rows (prefill), `split` for one row (decode). | Prefill of 1,000 tokens: 570 ms to 171 ms (3.3x). Cached decode: 40 to 129 tokens/sec (3.2x). | `blocked`: one thread computes a 4 x 4 block of outputs, so 8 loads feed 64 multiply-adds where the naive kernel needs 128. `split`: 64 threads share each output, so reading one row's weights uses the whole memory system: 26 to 210 GB/s. |
| [3b](docs/stage3b.md) | Layernorm and attention kernels that share each row among a workgroup. | Decode: 138 to 280 tokens/sec (2.0x), and 93 to 259 averaged over 1,000 tokens (2.8x). Prefill of 1,000 tokens: 165 ms to 91 ms (1.8x). | The same fault as the naive one-row matmul, fixed the same way: a long serial loop in a few threads becomes short slices in many. |
| [4](docs/stage4.md) | Weights stored as fp16 or int8, quantized in the browser; the arithmetic stays fp32. | fp16: 366 tokens/sec (1.31x) in 251 MB. int8: 397 (1.42x) in 128 MB. int8-mixed: 401 (1.44x) in 166 MB. | Fewer bytes to read per token. The gain stops well short of the byte ratio because once the weights are small the matmuls wait on per-weight arithmetic, not on memory. |
| [5](docs/stage5.md) | Speculative decoding: an n-gram drafter copies ahead from the text so far, and one cached pass checks the whole draft. Same tokens as without it. | Code with a repeated shape: 284 to 584 tokens/sec (2.05x) at fp32, 397 to 665 (1.68x) at int8-mixed. GPT-2's own loops: up to 2.8x, 905 tokens/sec. Ordinary prose: 0.99x to 1.02x. | Accepted draft tokens share a pass. But each extra row costs a quarter to a third of a pass with the `split` kernel, not nearly nothing, so a draft must be right 18% to 87% of the time to pay, depending on its length and the precision. |
| [Demo](docs/demo.md) | Every switch acts while text streams; live meter, running chart, memory bandwidth gauge. Redesigned afterwards around the text and the number, with one line of narration, a details drawer, and a guided tour that plays the whole story. | Nothing faster. A greedy run with nine switches flipped mid-stream gives the same 64 tokens as PyTorch. Stage 5 added its switch, colours for accepted and rejected drafts, and three live numbers. The redesign measured no slower than the page it replaced. | Every pipeline is compiled and every precision is on the GPU before the first prompt; a switch that invalidates the cache costs one prefill. |

### The charts

Stage 2. Without the cache a token's cost grows with the text; with it, a token costs nearly the same at length 1,000 as at length 20.

![Tokens per second and milliseconds per token against sequence length for the baseline, last-position logits, and the KV cache](docs/stage2/kv-cache.png)

Stage 3. Each matmul kernel alone with many rows and with one row, against the measured read peak, and what each does to prefill and to decode.

![Four panels: each matmul kernel's multiply-adds per second with 1,024 rows, each kernel's weight bytes read per second with one row against the measured read peak, prefill tokens per second against prompt length, and decode tokens per second against sequence length](docs/stage3/kernels.png)

Stage 3b. Where one cached decode step's time goes before and after, and prefill and decode end to end.

![Where one cached decode step's time goes with the naive and the fast layernorm and attention kernels, and prefill and decode speed end to end with each](docs/stage3b/others.png)

Stage 4. A decode step's time at each precision, decode speed across the context, and memory, speed, and quality side by side.

![Where one cached decode step's time goes with fp32, fp16, and int8 weights, decode speed across the context, and memory, speed, and quality side by side](docs/stage4/precision.png)

Stage 5. What a cached pass costs by its number of rows, and decode speed with drafting on against off on each workload.

![What a cached pass costs by its number of rows at fp32 and fp16, decode speed with speculative decoding on as a multiple of off for five workloads at three precisions, and the same for runs of 3,000 tokens](docs/stage5/speculative.png)

## Compared with other engines

The same weights and prompts on this Mac, on this engine and on llama.cpp, MLX, PyTorch, and transformers.js, every 32-bit run checked token for token against PyTorch. Decode, in tokens per second:

| Weights | This engine (browser, WebGPU) | transformers.js (browser, WebGPU) | PyTorch (Metal) | llama.cpp (Metal) | MLX (Metal) | llama.cpp (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32-bit | 276 | 110 | 232 | 320 | 334 | 345 |
| 16-bit | 365 | 118 | 303 | 471 | 507 | 594 |
| 8-bit | 393 | | | 574 | | 872 |

This engine is 2.5 times as fast as transformers.js on the same WebGPU and ahead of PyTorch on Metal. It is behind llama.cpp and MLX, by 14% to 17% at 32 bits and by more as the weights shrink, and its prefill of a 1,000-token prompt takes 89.5 ms against llama.cpp's 51.3. The fastest way to run GPT-2 small on this machine is llama.cpp on the CPU with 8-bit weights. [docs/comparison.md](docs/comparison.md) has the full table, the method, and the likely reason for each gap; `pnpm versus` reproduces it.

![Decode tokens per second and prefill time for every engine and precision](docs/comparison/comparison.png)

## Prefill and decode are different problems

A matmul in prefill and a matmul in decode are the same formula, and what limits them is different. Every weight is 4 bytes and takes part in one multiply-add per input row.

- **Decode has one row.** A token needs 123.5 million multiply-adds and 494 MB of weights. The arithmetic would take a tenth of a millisecond at the `blocked` kernel's rate; reading 494 MB takes 1.96 ms even at this GPU's 252 GB/s. The reading costs twenty times the arithmetic. Decode is **memory-bound**: the GPU waits on memory.
- **Prefill has one row per prompt token.** For a 1,000-token prompt the same 340 MB of block weights feed 84.9 billion multiply-adds. Reading them once takes 1.4 ms; the arithmetic takes 67 ms at the `blocked` kernel's rate. Prefill is **compute-bound**: memory speed is irrelevant.

So one kernel does not win both, and each of the two is nearly useless in the other's place. `blocked` does more arithmetic per load, which is what prefill needs, and with one row it leaves most of the GPU idle. `split` spreads one row's read over 16 times as many threads, which is what decode needs, and with many rows it does the same two loads per multiply-add as the naive kernel: it leaves a 1,000-token prefill at 578 ms, and `blocked` alone takes decode only to 77 tokens/sec. The engine uses one for exactly one row and the other for everything else. The two limits cross at about 20 rows.

This is also why the stages gain what they gain. The fast layernorm and attention kernels help both, because both had long serial loops in them. Smaller weights help decode because decode reads; fp16 turned out to help prefill too, which was not predicted.

## Speculative decoding: when it pays

A drafter guesses the next few tokens and the model checks the whole guess in one pass; the tokens it would have chosen itself are kept and the rest are thrown away. Here the drafter is not a model. It finds where the last three tokens occurred before, in the prompt or in what has been generated, and proposes what followed them. Details and every measurement are in [docs/stage5.md](docs/stage5.md).

It pays exactly as far as the text repeats. Decode tokens/sec over 256 new tokens with drafting off and on in the same session, at fp32: code with a repeated shape, 284 to 584 (2.05x, 77% of draft tokens accepted); a list whose entries share a frame, 269 to 360 (1.34x, 57%); the same code sampled at temperature 0.8, 272 to 474 (1.74x); GPT-2 small's own greedy loop, 282 to 795 (2.82x, 99%). On ordinary prose the drafter proposes 17 tokens in 255 and the speed is 270 against 274, no change. Over 3,000 tokens the repeating cases grow (code 2.87x, the loop 3.21x) and prose sampled at temperature 1.0 stays at 1.00x. Prose sampled at 0.8 gains 1.37x over 3,000 tokens, and that is not a point in its favour: by then GPT-2 small is repeating itself.

Two things hold it back. The gain is smaller with smaller weights (2.05x at fp32, 1.81x at fp16, 1.68x at int8-mixed on the same tokens), because quantization makes the one-token pass cheap and leaves the cost of an extra row where it was. And an extra row is not nearly free, which was the expectation for a memory-bound decode: the `split` kernel that makes one row fast reads every matrix again for each row, so a pass with 8 draft tokens costs 3.2 one-token passes at fp32 and 4.1 at int8-mixed. A kernel that carried several rows per read would roughly double the gain; it was not written. The estimate for the other design, GPT-2 small drafting for GPT-2 medium, is between a loss and 1.1x with the engine as it is, because on a memory-bound GPU small costs 0.4 of medium ([docs/stage5.md](docs/stage5.md#what-a-second-model-would-give-estimated)).

**The output is the same either way,** and that was checked, not assumed: every row of a multi-row pass has bit-identical logits to the same row in a one-token pass (15.6 million logits compared), greedy text matches PyTorch with drafting on and off on prompts where drafts are both accepted and rejected, and seeded sampled runs are identical on and off at every precision and across the end of the context. Getting there found two real divergences, both fixed and both now tested: the fast softmax kernel grouped its sums by the size of the pass, and the first loop let a draft cross the point where the context slides.

## What did not go as predicted

- **Tiling lost to blocking.** The classic tiled matmul (a workgroup copies tiles of the input and the weights into shared storage) was the planned prefill kernel. Alone with 1,024 rows it is 2.5x the naive kernel. A kernel with no shared storage, where one thread keeps a 4 x 4 block of sums in registers, is 7.1x. The mechanism that matters is loads per multiply-add: tiling still loads two values for every multiply-add, from the tile where the naive kernel loads from the buffer, and pays a copy and two barriers per tile. Laying the weights out contiguously, and `vec4` dot products, changed nothing. ([Stage 3](docs/stage3.md))
- **int8 fell short of its ceiling.** With the matmuls at 63% of a token and reading at 87% of the peak, stage 3b predicted at most 1.46x from fp16 and 1.89x from int8, and guessed 1.76x for int8. Measured: 1.31x and 1.42x. Halving the bytes took 0.84 ms off the matmuls where proportionality says 1.12; halving them again took off another 0.19 where it says 0.56. With small weights the kernel is no longer waiting for memory (it reads at 103 GB/s at int8). It is converting, multiplying, and adding 123.5 million weights per token, and unpacking a byte costs more than widening a half-float. ([Stage 4](docs/stage4.md))
- **int8 with a scale per row changes one next-token prediction in seven,** and nearly all of that comes from one tensor, the token table used as the output head. Keeping only that table in fp16 (`int8-mixed`) gives the same speed with 98.0% agreement where plain int8 has 85.6%. ([Stage 4](docs/stage4.md))
- **fp16 made prefill faster,** 1.23x at 1,000 tokens, where the prediction was little or nothing because prefill is limited by arithmetic and the arithmetic is still fp32. int8 made it 6% slower, as predicted. Why fp16 helps was not measured; the likely reason is in [stage 4](docs/stage4.md).
- **WGSL `tanh` is wrong for large arguments on this backend.** In Chrome 158 on Apple Metal, `tanh(43)` is 1, `tanh(44)` is 0, and from about 44.4 up it is NaN. GELU's inner term reaches the hundreds on real activations. The first comparison run caught the NaN at the first activation; the kernel clamps the argument to [-10, 10], which changes no fp32 result. ([Correctness](docs/correctness.md))
- **Extra rows in a decode pass were expected to be nearly free and are not.** Decode is memory-bound, so checking 8 draft tokens beside the real one should have cost little more than one row until arithmetic took over. Arithmetic takes over at the second row: each further row costs 0.75 to 0.9 ms of matmul time at fp32, fp16, and int8 alike, against 2.3 ms for the first at fp32. `split` gets its speed from 64 threads sharing one output of one row, and shares nothing between rows. So speculative decoding tops out near 3x here with every draft right, and loses ground as the weights shrink.
- **"Lossless by construction" needed two fixes.** A kernel that sliced a row by the pass's length, and a loop that drafted across the sliding context's edge, each gave different logits or tokens with drafting on. Both were caught by exact-equality checks, the second only by a benchmark long enough to reach the edge.
- **A slow model froze the page that was showing it.** Without the cache a pass is one command buffer of about a second of GPU work, and the browser drew 5 frames a second until it finished, so the opening of the tour's first recording looked like a broken video (3 distinct frames a second in the baseline beat). Handing a slow pass to the GPU six kernels at a time gave 22, for 2% of the baseline's rate, with the logits identical bit for bit ([demo](docs/demo.md#the-page-stays-smooth-while-the-model-is-slow)).
- **The page slowed the model it was showing.** The demo page's first version repainted on every frame and ran a third slower in a visible window than headless (206 against 321 tokens/sec), with the matmuls' own GPU time up. Painting 10 times a second removed the difference (330 against 337). The video recorder had the same effect until it captured smaller frames. ([Demo](docs/demo.md))
- **Sustained load is slower than a short burst on this Mac.** A 256-token pass that takes 143 ms took 209 ms after two minutes of continuous full GPU load and was back at 142 ms a minute later. Long uncached runs are sustained-load numbers. ([Stage 2](docs/stage2.md))

## How every number was measured

- **Hardware and power.** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, macOS 27.2.1, on AC power with Low Power Mode off. `pnpm bench` reads the power state with `pmset` and writes it into every result. The stage 1 numbers in [docs/stage1.md](docs/stage1.md) were taken on battery in Low Power Mode and are kept for the record only.
- **Browser.** The installed Google Chrome 158.0.8127.37, headless unless a line says otherwise, WebGPU adapter `apple / metal-3`. Every script prints the adapter and refuses a software fallback.
- **Time is taken after the work is done.** GPU work is asynchronous, so a token is timed with `performance.now()` from starting its pass to holding the sampled id, after the logits have been read back with `mapAsync`. Nothing is timed at submit. Shader compilation is excluded by an untimed warm-up.
- **Prefill and decode are reported separately.** Prefill is a pass over many tokens: the first token, or one pass over a prompt measured alone. Decode is every token after it.
- **Workload.** Decode: the prompt `Hello, I'm a language model,` (8 tokens), greedy, to 16, 256, or 1,000 new tokens, 3 runs, median with the range; the generated ids are checked against PyTorch's in the same run. Prefill: the same sentence repeated to the stated length, 5 repetitions, median.
- **Kernel-level numbers** are GPU timestamp queries around single dispatches, with Chrome started so that it does not coarsen them, median of the timed repetitions.
- **Memory bandwidth** is bytes of weights read divided by time, against 252 GB/s, the best rate of a kernel that does nothing but read (`pnpm bench --mode roofline`). Apple quotes 273 GB/s for the M4 Pro's memory; this project did not verify that figure.
- **Quality** is perplexity and next-token agreement over four passages written for this project, 1,110 predicted positions, and greedy continuations of five prompts.
- **Correctness comes first.** No performance number was taken for a kernel or setting that had not passed `pnpm compare`.
- **The raw data is committed.** Per-token timings, profiles, and session logs for every table are under `docs/stage2/`, `docs/stage3/`, `docs/stage3b/`, `docs/stage4/`, `docs/stage5/`, `docs/baseline/`, and `docs/demo/`, and `pnpm chart` redraws the charts from them.

Numbers on the demo page are the page's own (a different prompt, sampling, a context that slides, a visible window) and are not benchmark numbers; [docs/demo.md](docs/demo.md) lists them beside the benchmark's.

## Checking correctness

`pnpm reference` runs Hugging Face GPT-2 in PyTorch (CPU, fp32) on two prompts and saves 123 intermediate tensors for each. `pnpm compare` runs the engine in real Chrome on this machine's GPU and compares every tensor in forward order, so the first diverging layer is the first failing row. Details and results are in [docs/correctness.md](docs/correctness.md).

**Tolerance.** A tensor passes when its largest error is within 10 times the gap between fp32 and fp64 PyTorch at that tensor (with a floor of 1e-6 relative). Two correct fp32 implementations add in different orders and legitimately differ by rounding, by an amount that depends on the tensor, so the reference measures that amount per tensor and does not guess one number. The engine is at most 3.8 times that gap from PyTorch. `pnpm compare --inject eps` shows the check has teeth: with layernorm epsilon 1e-6 for 1e-5 it fails at the first layernorm at 117 times tolerance, though the top-5 tokens and all 64 greedy tokens still match.

**Quantized weights** are compared with PyTorch running byte-identical quantized weights (the engine's buffers are read back and hashed against PyTorch's), so quantization error cannot hide a kernel bug. For these checks only, each tensor's rounding scale is the larger of two measured gaps, with the quantized weights and with the fp32 weights. The reason: the fp32-to-fp64 gap is a single sample of how much a tensor rounds, and where one huge element decides the largest error that sample can land near zero. With int8 weights on the short prompt it did (0.4 ulps at the residual stream's largest element, where the same element with fp32 weights is 22 ulps away), and the engine failed 4 tensors by at most 8%. `python/rounding_scale_check.py` recomputes that element in numpy in the blocked kernel's order and lands 3.5 ulps from exact where PyTorch lands 1.5, and with fp32 weights PyTorch itself is 18 ulps off, so errors of that size there are rounding. The fp32 comparison is untouched. ([Stage 4](docs/stage4.md))

**Switching settings mid-generation** is checked in the same command: greedy fp32 with nine switches at fixed token positions (cache off to on, naive to fast kernels, and back) gives 64 of 64 tokens equal to PyTorch's and to the plain greedy run, and a run that changes precision every 16 tokens matches a fresh run at each precision.

**Speculative decoding** is checked for equality, not closeness: rows of a multi-row pass against the same rows alone, bit for bit, with every one-row kernel and at every precision; greedy runs with drafting off and on against PyTorch on prompts where drafts are both accepted and rejected; and seeded sampled runs off against on, including one that slides the context twice ([docs/correctness.md](docs/correctness.md)).

## Run it

Needs Node 23.6+ (the scripts are TypeScript run directly by Node), pnpm, [uv](https://docs.astral.sh/uv/) for the Python reference, ffmpeg for `pnpm record`, and Google Chrome.

```sh
pnpm install
pnpm fetch-weights     # downloads GPT-2 small from Hugging Face into weights/gpt2 (548 MB, sha256 checked)
pnpm dev               # the demo page at http://localhost:5173
pnpm reference         # only for pnpm compare: PyTorch reference dumps into reference/ (814 MB; creates python/.venv on first run, ~800 MB)
```

`weights/` and `reference/` are not in this repository or its releases: the two commands above recreate them. The Python side loads the same `weights/gpt2` folder, so the model is on disk once.

![The demo page with every step on: the prompt and the streaming text on the left, tokens per second, the memory bandwidth gauge and the running chart on the right, and the five steps of the journey along the bottom](docs/demo/demo-page.png)

On the page: press **Play the tour** to watch the whole story with narration, or type a prompt, press Generate, and flip the five steps along the bottom while the text streams. "Naive baseline" and "Everything on" are the two ends, and **Details** holds the sampling settings, the definitions, and every finished run. The page needs a browser with WebGPU and says so plainly if there is none; with every precision resident it holds 869 MB on the GPU. [docs/demo.md](docs/demo.md) explains each number on it.

| Command | What it does |
| --- | --- |
| `pnpm dev` | Serves the demo page at http://localhost:5173, with the comparison and benchmark pages linked from it. |
| `pnpm compare` | Runs the engine in real Chrome on this machine's GPU and compares every saved tensor with PyTorch, at fp32 and, for each quantized precision, with PyTorch running the same quantized weights; then checks that switching settings mid-generation changes nothing, and that speculative decoding changes nothing: rows of a multi-row pass bit for bit, greedy and seeded runs with drafting off and on. Exits non-zero on a mismatch. |
| `pnpm bench` | Tokens/sec in real Chrome, prefill and decode reported separately. `--config baseline`, `last`, or `kv-cache`, with `--matmul` and `--matvec` naming the matmul kernels for many rows and for one row, `--others fast` for the fast layernorm and attention kernels, and `--precision fp16`, `int8`, `int8-mixed`, or `int8-tensor` for how the weights are stored. `--mode prefill`, `--mode breakdown`, `--mode quality` (memory and output quality at every precision), `--mode kernels` (each matmul kernel alone), and `--mode roofline` (read bandwidth) for the other measurements. Results also go to `bench-results/`. `--mode passes` times a cached pass over 1 to 17 rows and prints the break-even acceptance rate; `--mode speculate` runs the workloads of `src/bench/workloads.ts` with speculative decoding off and on (`--tokens 3000 --slide 256` for long runs, `--precisions`, `--policy`, `--maxDraft`, `--minMatch` to vary it) and fails if the tokens differ. |
| `pnpm chart` | Redraws `docs/stage2/kv-cache`, `docs/stage3/kernels`, `docs/stage3b/others`, `docs/stage4/precision`, and `docs/stage5/speculative` (`.svg` and `.png`) from the runs saved beside them. |
| `pnpm versus` | Runs the same two prompts on this engine, transformers.js, llama.cpp, PyTorch, and MLX, interleaved over five rounds, checks every run's tokens against PyTorch's, and saves every run to `docs/comparison/results.json`. `--engine <name>` runs one of them. `pnpm versus:setup` first fetches the other engines and their model files into `engines/` (about 3 GB, gitignored); `pnpm versus:chart` redraws the chart and prints the tables. macOS on Apple silicon only. [docs/comparison.md](docs/comparison.md) has the method. |
| `pnpm tune` | Predicts, without the GPU, the speedup of every drafter setting and draft-length policy on the token streams saved by `pnpm bench --mode speculate`, priced with the pass times saved by `--mode passes`. |
| `pnpm record` | Records the demo page playing its guided tour in a visible Chrome window: a title card, the naive baseline, each step switched on in the order it was built, speculative decoding on code and on prose, and an end card with that run's own numbers. It presses "Play the tour" and does nothing else, then counts the distinct frames per second in each beat and fails the take if the page stalled. Writes `renders/demo.mp4` (1920 x 1080, about 90 seconds), ten stills, and what the page measured. Run it on AC power with nothing else busy; the end card states the power state and says so if the machine was loaded. Needs ffmpeg. |
| `pnpm pad` | Synthesizes `audio/pad.wav`, a calm pad to sit under the video: four slow chords, soft bells, a reverb. Arithmetic only, so it has no license. |
| `pnpm score --track audio/pad.wav` | Puts a music track under `renders/demo.mp4` without re-encoding the picture: fades, a fixed gain to -20 LUFS, true peak under -1.5 dBTP, AAC. Prints the measured loudness. [docs/demo/music.md](docs/demo/music.md) has the tracks and their licenses. |
| `pnpm versus:video` | Adds the comparison with other engines to the end of `renders/demo.mp4`: a 15-second card after the tour's end card, with every 32-bit configuration in `docs/comparison/results.json`, fastest first. Every number and name on the card is read from that file, and the script stops if the results no longer support the card's sentences. The take's frames are copied, not re-encoded. Writes `renders/demo-versus.mp4`; `pnpm score --video renders/demo-versus.mp4 --track audio/first-light-particles.wav` then adds the music. |
| `pnpm test` | Unit tests: safetensors parser, tokenizer against Python, sampler, weight quantization, the n-gram drafter, the draft-length policy, replay, and the break-even arithmetic. |
| `pnpm inspect-weights` | Lists every tensor in the checkpoint using the project's own parser. |
| `pnpm typecheck` | `tsc --noEmit`. |

`compare`, `bench`, and `record` start the dev server and drive the installed Chrome through `playwright-core` (no browser download). `compare` and `bench` run headless by default; add `--headed` for a visible window. On this Mac, headless Chrome reports `apple / metal-3`, the real GPU.

## Where the detail is

| Document | What is in it |
| --- | --- |
| [docs/engine.md](docs/engine.md) | The source layout, every kernel, how a forward pass and the KV cache are put together, the runtime switches, and switching between tokens. |
| [docs/correctness.md](docs/correctness.md) | The reference, the tolerance, the results, the GPT-2 details that had to be right, and the switching checks. |
| [docs/stage1.md](docs/stage1.md) | The first baseline numbers (on battery) and this GPU's limits as WebGPU reports them. |
| [docs/stage2.md](docs/stage2.md) | The KV cache: decode and prefill tables, where a cached token's time goes, achieved bandwidth. |
| [docs/stage3.md](docs/stage3.md) | The matmul kernels: each alone, the variants that isolate the mechanism, the read peak, end-to-end results. |
| [docs/stage3b.md](docs/stage3b.md) | The layernorm and attention kernels, and the prediction for quantization. |
| [docs/stage4.md](docs/stage4.md) | fp16 and int8: predicted against measured, prefill, quality, where int8 loses accuracy, how the quantized modes are checked. |
| [docs/stage5.md](docs/stage5.md) | Speculative decoding: what a pass costs by its rows, the break-even, how the output is kept identical and the two divergences found, the drafter's tuning, five workloads, long runs, and the estimate for a second model. |
| [docs/comparison.md](docs/comparison.md) | This engine against llama.cpp, MLX, PyTorch, and transformers.js on the same Mac: the table, where it wins and loses and why, and how it was measured. |
| [docs/demo.md](docs/demo.md) | The demo page: what is on it and why it looks the way it does, the guided tour, what each switch does mid-generation, the gauge's definition, and the recorded runs. |
| [EXPLAINED.md](EXPLAINED.md) | The whole project for a reader new to GPU kernels: the concepts, the five steps, the ideas to take away, and questions to test yourself. |

## The recordings

[docs/video/demo.mp4](docs/video/demo.mp4) is the demo video: 103 seconds, 1920 x 1080. The first 88 seconds are the page playing its own tour with nothing composited. The last 15 are a card comparing this engine with four others, which `pnpm versus:video` draws from [docs/comparison/results.json](docs/comparison/results.json); it is a separate benchmark from the tour's live numbers, and [docs/comparison.md](docs/comparison.md#in-the-demo-video) says how the two differ. The music was added afterwards. The text GPT-2 wrote in the video and the numbers on the card are in [docs/demo/demo-run.json](docs/demo/demo-run.json). The [v1.0 release](https://github.com/retrogtx/gpt2-webgpu/releases/tag/v1.0) holds the other recordings: the video as first published, without the comparison, the same take silent and with a second music track, the first demo page's recording, and a short recording from each stage.

## How this was built

Amrit Rai directed AI coding agents that wrote the implementation, one stage at a time. Each stage had to pass the layer-by-layer comparison with PyTorch, and be measured, before the next one began. Each stage's prediction, result, and raw data are in `docs/`.

## Credits and license

- **GPT-2** is by OpenAI (Radford et al., 2019). Its weights are not redistributed here: `pnpm fetch-weights` downloads them from Hugging Face (`openai-community/gpt2`) and checks their SHA-256.
- **The tokenizer** is [gpt-tokenizer](https://github.com/niieani/gpt-tokenizer) (MIT), the one part of inference that is a library. It is tested against the Python tokenizer.
- **The reference** is PyTorch and Hugging Face Transformers, run locally by `pnpm reference`.
- **The music in the video** is "First Light Particles" by Yoiyami, CC0 1.0: [docs/video/MUSIC-LICENSE.txt](docs/video/MUSIC-LICENSE.txt).
- **Tooling:** Vite, TypeScript, Vitest, and playwright-core driving the installed Chrome.

The code and documents in this repository are under the [MIT license](LICENSE), copyright 2026 Amrit Rai.
