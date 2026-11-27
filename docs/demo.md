# The demo page

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.

![The demo page with every optimization on: 329 tokens/sec, the gauge at 138 GB/s, and the running chart with a mark at each switch](demo/demo-everything-on.png)

`pnpm dev` serves the page at http://localhost:5173. It runs one generation and lets every optimization be switched while the text streams, so the effect of each is something you watch, not something you compare across two runs. `pnpm record` drives it through the whole journey and saves a video.

## What is on the page

- **A prompt box, Generate, and Stop.** Sampling settings (length, temperature, top-k, seed) are folded away below the controls.
- **A switch for each optimization, grouped by the stage that built it:** the KV cache and last-position logits (stage 2), the matmul kernel for the prompt (`naive`, `tiled`, `blocked`) and for each new token (`naive`, `split`) (stage 3), the fast layernorm and attention kernels (stage 3b), and how the weights are stored (`fp32`, `fp16`, `int8`, `int8-mixed`) (stage 4). Each has one line saying what it does. `split-transposed` and `int8-tensor` are not on this page; they are engine options and Benchmark rows. Stage 5 added one more: speculative decoding.
- **Two presets,** "Naive baseline" and "Everything on" (the second uses `int8-mixed` weights and turns speculative decoding on), so the whole journey is two clicks apart.
- **Tokens/sec right now:** tokens finished in the last second (and at least the last four), counted when a token's logits have been read back from the GPU and it has been sampled. The window starts again at every switch and after every prefill, so the number is the current setting's and not a blend.
- **Prefill, separately:** the time of the last pass that processed many tokens at once, how many, and the time per token. With the cache on this is the first token, the pass after a switch that needs the cache refilled, and the pass after the context slides.
- **Decode tokens/sec over the whole run,** and the count of tokens generated and tokens in context.
- **A running chart** of tokens/sec against seconds on a log scale, with a dashed line and a label where each switch was flipped and the typical rate (the median) written above each stretch.
- **The memory bandwidth gauge,** described below.
- **The text,** one `span` per token, with a blue tag where each switch happened. Under it, every finished run with its settings and switches; when an earlier run had the same prompt, seed, and sampling settings, the text is marked from the first token that differs.
- **Speculative decoding's colours and numbers** ([stage 5](stage5.md)). A draft token the model agreed with has a green background. A rejected draft is shown struck through in red ahead of the model's own token, which is underlined in red; the struck-through draft is removed 0.8 seconds later, so the text that remains is the text. Three tiles under the meter cover the last 256 decode passes since the last switch: the share of draft tokens accepted, tokens per pass (1.00 without drafts), and the speed against one token per pass. That last one is tokens over the time of those passes, times the mean time of the last 64 one-token passes of the same run; it is the page's estimate, and the chart's medians before and after the switch are the measurement. While drafts are being accepted the gauge keeps showing the one-token passes, because a multi-row pass has no single figure for bytes read.

The page repaints 10 times a second and the chart 5 times, not on every frame. That is deliberate; see "The page competes with the model" below.

## What a switch does in the middle of a generation

Before the first prompt the page compiles every pipeline and runs each once, in 18 settings (three prompt kernels by two token kernels by two layernorm-and-attention settings at fp32, then the three quantized precisions by the same two settings), and keeps every precision's weights on the GPU: 869 MB in all, where fp32 alone is 498 MB. On this Mac, with the weights served from local disk, the page is ready about 4 seconds after it opens. After that a switch has nothing to compile and nothing to quantize.

A switch is applied after the token in flight. Every one of them is live; none waits for the next run.

| Switch | What the next token does | Cost |
| --- | --- | --- |
| KV cache on | One prefill over the text so far fills the cache; after that each token runs one row. | One prefill: 257 ms for 477 tokens with the naive matmul in the recorded run. |
| KV cache off | Reruns the whole text, as every token after it will. | None. |
| Logits for the last position only | Skips the output head for every row but the last. No effect with the cache on, which computes one row anyway. | None. |
| Matmul for the prompt | With the cache on, refills the cache with one prefill using the new kernel. The cached keys and values would still be valid; the refill is on purpose, because the prefill is the only pass this kernel takes part in once the cache is on, so this is how the change shows. The prefill tile lights up with the new time. | One prefill. |
| Matmul for each new token | Uses the new kernel. The cache is kept. | None. |
| Fast layernorm and attention | Uses the new kernels. The cache is kept. | None. |
| Speculative decoding | Before each decode pass the drafter is asked for a guess. With one, the pass runs the last token and the guess, keeps what the model agrees with, and rolls the cache back to that. With none, the pass is the ordinary one-token step. The cache is kept. | None to switch. A pass with drafts costs more than a one-token pass and pays only if enough of them are right ([stage 5](stage5.md)). |
| Weight precision | Refills the cache with one prefill, because keys and values computed from fp32 weights are not the ones int8 weights give. | One prefill, 18 to 25 ms for 256 tokens with everything on. |

**Where the engine refuses a combination.** fp16 and int8 weights are read only by the `blocked` and `split` kernels. While an older kernel is selected the three quantized precision buttons are disabled and the line under them says which kernels to choose first. Choosing an older kernel while the weights are quantized sets the weights back to fp32 and says so in the same place.

Speculative decoding needs the KV cache, since a draft is checked by a cached pass. With the cache off its switch is disabled and the line under it says why; turning the cache off while it is on turns it off and says so.

**When the context is full.** GPT-2 holds 1,024 tokens, and with everything on that is three seconds of text. The page keeps the most recent 256 tokens, runs them as a new prompt (one prefill, about 25 ms), and goes on. GPT-2's positions are absolute, so the kept tokens are processed again from position 0. The page also does not stop at the end-of-text token.

## The gauge

**Definition, as the page states it:** GB/s = bytes of weights the matmuls read for one token (each matrix once, at the current precision) ÷ the GPU time those matmuls took.

- **The bytes** are the 49 weight matrices a pass multiplies by: four per block and the token table for the output head. 494 MB at fp32, 247 MB at fp16, 124 MB at int8, 162 MB at int8-mixed (`matmulWeightBytes` in `src/engine/bandwidth.ts`).
- **The time** is the sum of those matmul dispatches' GPU time from timestamp queries, taken on one decode pass in 8, starting with the first decode pass after a switch, and averaged over the last 6 timed passes.
- **The scale** runs to 300 GB/s with a solid mark at 252 GB/s, the fastest this GPU was measured to read (`pnpm bench --mode roofline`, [stage 3](stage3.md)), and a dashed mark at 273 GB/s labelled as Apple's figure, quoted, not verified.
- **The pale line inside the bar** is the second figure: all the weights one token reads (`weightBytesPerToken`, 495 MB at fp32) times the tokens/sec right now. It is the Benchmark page's "weights read: GB/s" row, computed by the same function.

It agrees with the Benchmark page's breakdown for the same settings (KV cache, `blocked`, `split`, fast kernels):

| Matmuls, GB/s | fp32 | fp16 | int8 | int8-mixed |
| --- | ---: | ---: | ---: | ---: |
| Benchmark breakdown ([stage 4](stage4.md)) | 221 | 177 | 103 | 138 |
| The page, in the recorded run | 220 | 178 | 102 | 138 |

The whole-token figure depends on the token rate, and so on the context length. The Benchmark breakdown gives 137 GB/s at 16 cached positions falling to 124 at 980 for fp32 (rerun on 2026-11-27 after the page was built); the page showed 122 GB/s in the recorded run, where the context cycles between 256 and 1,024 tokens and the recorder is running.

**The caption under the gauge follows the settings.** The one that matters most: with fp16 or int8 weights the tokens/sec go up and the GB/s go down, and the caption says so when it happens ("Fewer bytes per token (124 MB), so tokens/sec went up, but GB/s went down: the matmuls no longer wait for memory. They are busy turning each stored weight into a number."). At fp32 with everything on the bar sits at 87 to 88% of the measured peak; at int8 it is at 41%.

**Timestamps in ordinary Chrome.** Started without `--enable-webgpu-developer-features` (or `--enable-unsafe-webgpu`, which the project's scripts pass), Chrome coarsens GPU timestamps: every kernel's duration came out as a multiple of about 0.066 ms, where a one-row matmul dispatch takes 0.01 to 0.6 ms. The page detects this (every duration in a pass is a multiple of one large step), averages over 24 timed passes in place of 6, and says so in the definition line. Measured that way the fp32 figure read 215 and 217 GB/s in the two readings taken at full speed, against 216 to 220 with exact timestamps. Where a browser has no `timestamp-query` at all the bar shows the whole-token figure and the definition line says that.

## What the recorded run measured

`renders/demo.mp4` (112 seconds) has two generations. The first is 13,990 tokens in 88 seconds from a 413-token prompt (`scripts/record-prompt.txt`), temperature 1.0, top-k 40, seed 1, starting on the naive baseline with each switch flipped in the order the project built them, ending on speculative decoding. Tokens/sec is the median of the page's ten-a-second readings between one switch and the next, with the lowest and highest in brackets; the gauge and prefill columns are what the page showed 1.2 seconds before the next switch.

| Switched on | Tokens/sec right now | Matmuls | Whole token | Last prefill |
| --- | ---: | ---: | ---: | --- |
| naive baseline | 3.1 (3.0 to 3.2) | 1.7 GB/s | 1.5 GB/s | 413 tokens: 0.82 ms per token, 338 ms |
| last-position logits | 4.1 (4.0 to 4.1) | 2.3 GB/s | 2.0 GB/s | 413 tokens: 0.82 ms per token, 338 ms |
| KV cache | 34.7 (33.4 to 35.9) | 27 GB/s | 17 GB/s | 477 tokens: 0.54 ms per token, 258 ms |
| prompt matmul: blocked | 32.5 (30.9 to 33.1) | 27 GB/s | 16 GB/s | 776 tokens: 0.16 ms per token, 120 ms |
| token matmul: split | 80.0 (65.0 to 98.5) | 216 GB/s | 37 GB/s | 256 tokens: 0.13 ms per token, 34 ms |
| fast layernorm and attention | 224.3 (196.8 to 243.9) | 220 GB/s | 114 GB/s | 256 tokens: 0.11 ms per token, 27 ms |
| fp16 weights | 290.8 (163.9 to 327.9) | 178 GB/s | 76 GB/s | 256 tokens: 0.07 ms per token, 18 ms |
| int8 weights | 307.1 (224.4 to 363.0) | 102 GB/s | 39 GB/s | 256 tokens: 0.09 ms per token, 23 ms |
| int8-mixed weights | 313.0 (213.9 to 362.5) | 138 GB/s | 56 GB/s | 256 tokens: 0.10 ms per token, 25 ms |
| speculative decoding | 324.1 (240.2 to 390.2) | 138 GB/s | 49 GB/s | 256 tokens: 0.09 ms per token, 24 ms |

With speculative decoding on, the prose gave the drafter little: 422 of 906 draft tokens accepted, 1.17 tokens per pass, and the page's own comparison read 1.01x. The second generation is the same switch on text that repeats, the code prompt of the benchmark's `code-sampled` workload at temperature 0.8 with everything else on: a median of 324 tokens/sec before the switch and 858 after, 6,617 of 6,772 draft tokens accepted, 13.1 tokens per pass.

**Why temperature 1.0.** The demo stage's recording used 0.8, and by its end the text was one sentence repeated. That is GPT-2 small at 0.8 over thousands of tokens, not the engine; at 1.0 with top-k 40 it does not happen in runs of 12,000 to 16,000 tokens with three seeds ([stage 5](stage5.md#the-headline-videos-text) has the measurements). In this recording the share of tokens repeating earlier text, per 2,000 tokens, was 5% 5% 5% 15% 55% 36% 21%: varied text that late in the run settles into the numbered clauses of a statute for a while. No repetition penalty or other change to the model was made.

`renders/speculation.mp4` (41 seconds) is speculative decoding alone, switched on six seconds into a generation, twice: on `code-sampled` (322 → 850 tokens/sec, 6,628 of 6,783 draft tokens accepted) and on the benchmark's prose prompt at temperature 1.0 (319 → 309, 123 of 426 accepted).

**Conditions.** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB, on AC power with Low Power Mode off (`pmset` read just before), 2026-11-27, Chrome 158.0.8127.37 in a visible window, adapter `apple / metal-3`, the page at 1280 x 1040 at 2x with Chrome's screencast capturing it at 1920 x 1560. The same numbers are in `docs/demo/demo-run.json` and `docs/stage5/speculation-run.json`.

These are the page's numbers, not benchmark numbers, and they are lower than the Benchmark tables in three places for reasons that are understood:

- **The first two rows are slow because the prompt is long.** Without the cache every token reruns 413 to 480 tokens of text; the Benchmark's 34 tokens/sec for the baseline is on an 8-token prompt.
- **fp32 with everything on reads 224 tokens/sec where the benchmark has 259 averaged over 1,000 tokens.** The page's context cycles between 256 and 1,024 tokens (the benchmark's grows from 8), one pass in 8 carries timestamp queries, and the page is painting and being captured. Headless and without the recorder, the same page over 16 seconds gave 240 tokens/sec without the timed passes and 215 to 226 with them.
- **`token matmul: split` ranges from 65 to 99 tokens/sec** inside one setting, because the naive attention kernels slow down as the context fills, and the stretch crossed a slide from 1,024 tokens back to 256.

## The page competes with the model

Two things were found while building the page, both measured with everything on at int8-mixed in 12-second runs:

- **Painting on every frame cost a third of the speed.** The first version added text and redrew the numbers on every animation frame. In a visible window that gave a median of 206 tokens/sec where headless Chrome gave 321, and the gauge showed the matmuls themselves running slower (78 GB/s against 137). Painting 10 times a second gave 330 in a visible window against 337 headless. The page shares the GPU with the model, and the browser's own drawing takes time from it.
- **The recorder can do the same.** Capturing full 2x frames at JPEG quality 92 held the page at a median of 212 to 246 tokens/sec. Capturing at the size the video is encoded at (1920 x 1560, quality 80) left it at 313 in the recorded run.
- **Colouring draft tokens costs nothing measurable.** It sets a class on spans the page already makes and removes a rejected draft's span on a later repaint, with no animation. With speculative decoding on, a visible window ran 1% to 3% behind headless, the same as with it off ([stage 5](stage5.md#on-the-page)).

In the slow state the matmuls' own GPU time roughly doubles (from 1.20 ms to mostly between 2 and 3 ms per token at int8-mixed), and full speed comes back for about 0.8 seconds after every prefill. That pattern fits the GPU running at a lower clock when its work arrives in short bursts with gaps between them, and being pushed back up by a heavy pass. The GPU's frequency was not measured, so that is a likely cause and not an established one.

## Engine changes behind the page

Holding pipelines and precisions resident was not quite enough for live switching. What changed in the engine, all in commit `4ebeb47` unless noted:

- **`engine.setOptions(options, keepCache)`.** With `keepCache` the KV cache's contents and length survive the change. Whether they are still usable is the caller's decision; `generate` makes it with `cacheSurvives`.
- **A plan cache.** The uniform buffers and bind groups for a set of options are built once and kept, keyed by the options, so going back to a setting costs nothing. It is dropped whenever a quantized or transposed copy is released, since plans bind those buffers.
- **Quantized copies are kept per storage format, not per precision,** so `int8-mixed` shares `int8`'s block matrices and `fp16`'s token table. `engine.retainQuantized = true` keeps every copy resident; the default still frees the copies a new precision does not use.
- **`generate` reads `engine.options` before every token** and refills the cache with one prefill when the cache it has no longer applies. It gained `slideTo` (what to keep when the context is full) and `profileEvery` (GPU timestamps on one decode pass in N, starting with the first after a change of options; the second half is in commit `d9538fd`).
- **`src/engine/bandwidth.ts`** holds the two byte counts and the two peaks, so the page and the Benchmark page compute from one place.

No kernel changed in the demo stage. Stage 5 later changed `softmax_parallel` and added `extend(..., { everyRow })` and `rollback`; see [stage5.md](stage5.md).

## Checking that switching is safe

`pnpm compare` ends with two checks ([correctness](correctness.md)): a greedy fp32 run with nine switches at fixed token positions produces the same 64 tokens as the plain greedy run and as PyTorch, and a run that changes precision every 16 tokens matches, stretch by stretch, a fresh run at that precision from the same text.
