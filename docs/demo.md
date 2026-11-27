# The demo page

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.

![The demo page with every step on: the prompt and the streaming text on the left, tokens per second, the memory bandwidth gauge and the running chart on the right, and the five steps of the journey along the bottom](demo/demo-page.png)

`pnpm dev` serves the page at http://localhost:5173. It runs one generation and lets every optimization be switched while the text streams, so the effect of each is something you watch, not something you compare across two runs. **Play the tour** plays the whole story unattended, and `pnpm record` records the page playing it.

The screenshots in this document are from the recording of the tour, made on AC power on a quiet machine. [What the recordings measured](#what-the-recordings-measured) has both.

## What is on the page

The page is one screen, laid out for 1280 x 720 and scaled with the window, so a 1920 x 1080 recording is the same layout, larger. Below 860 pixels wide it becomes one scrolling column.

- **One line of narration,** in large type under the header. It says in plain words what the last switch changed and why the number moves. Beside its label it shows the measured before and after: the typical tokens/sec in the three seconds before the switch and since it, and for a change of weight precision the gauge's GB/s as well.
- **The text,** on the left: the prompt, Generate and Stop, and the model's words as they are written, with the end of the prompt in grey ahead of them. A prompt that looks like code is set in a monospaced face.
- **Tokens per second,** on the right, as the largest thing on the page: tokens finished in the last second (and at least the last four), counted when a token's logits have been read back from the GPU and it has been sampled. The window starts again at every switch. The number is refreshed ten times a second and eased toward each new reading over about half a second, so a jump reads as a climb. A tag beside it says how much faster or slower the page is than before the last switch.
- **Three small figures** under the number: the last prefill, tokens/sec over the whole run, and tokens in context. With speculative decoding on they become the share of drafts accepted, tokens per pass, and the speed against one token per pass.
- **The memory bandwidth gauge,** described below, and **a running chart** of tokens/sec against seconds on a log scale, with a dashed line and a label where each switch was flipped and the typical rate (the median) written above each stretch.
- **The journey,** along the bottom: five steps in the order the project built them. Step 1 is the KV cache and last-position logits (stage 2); step 2 the matmul kernel for the prompt (`naive`, `tiled`, `blocked`) and for each new token (`naive`, `split`) (stage 3); step 3 the fast layernorm and attention kernels (stage 3b); step 4 how the weights are stored (`fp32`, `fp16`, `int8`, `int8-mixed`) (stage 4); step 5 speculative decoding (stage 5). A step's number turns to the accent colour once anything in it has left the baseline, and the step that was just flipped is ringed for a moment. "Naive baseline" and "Everything on" are the two ends (the second uses `int8-mixed` weights and turns speculative decoding on). `split-transposed` and `int8-tensor` are not on this page; they are engine options and Benchmark rows.
- **Speculative decoding's colours** ([stage 5](stage5.md)). A draft token the model agreed with is tinted. A rejected draft is shown struck through ahead of the model's own token, which is underlined; the struck-through draft is removed 0.8 seconds later, so the text that remains is the text. A long rejected draft is cut to its first 24 characters. A legend under the text appears with the switch.
- **Details,** a drawer behind the button of that name, with everything the main view leaves out: sampling and length (new tokens, temperature, top-k, seed, and the fresh-continuation setting below); what each switch does; every live number with its full label, including the three speculative figures, which cover the last 256 decode passes since the last switch and compare with the mean of the last 64 one-token passes of the same run; the gauge's definition, its marks, its whole-token figure, and a sentence that says what the gauge means at the current settings; how the page measures; every finished run with its settings and switches, marked from the first token that differs from an earlier run with the same prompt, seed, and sampling settings; and the GPU adapter with its limits.

**Fresh continuations.** GPT-2 small drifts into repeating itself over a few thousand tokens, which at 300 tokens/sec is ten seconds. With "start a fresh continuation every N tokens" set (0 by default, so off), the page starts again from the prompt with the next seed whenever N tokens have been written or the model ends the text. The run, its chart, and its numbers carry on, and the pass over the prompt stays inside the rolling tokens/sec like any other token. The tour uses 600.

The page changes its text and numbers 10 times a second and the chart 5 times, not on every frame, and everything that moves (the switch thumbs, the gauge bar, the ring on a step, the camera) moves by `transform` or `opacity` alone. The gauge bar eases only in the 2.5 seconds after a switch; easing every small change kept Chrome compositing 60 frames a second. See "The page competes with the model" below.

Two small things in the text card. An accepted draft token that is white space alone is not tinted: tinted indentation reads as a block, not as tokens. And while a pass takes 150 ms or longer, a thin line sweeps across the top of the text for as long as the last pass took, so a wait reads as the model working ([below](#the-page-stays-smooth-while-the-model-is-slow)).

## The tour

One button plays the whole story on the real page. It uses the same code path a click does: it sets the prompt and the sampling settings, presses Generate, and calls the same function the switches call. Escape or "Stop the tour" stops it and leaves the switches where they are. Manual use is unchanged while it is not playing.

| Beat | What happens | What it runs |
| --- | --- | --- |
| Title card | "A language model, running in this browser tab." | Nothing yet. |
| The naive baseline | The whole page, then the text and the number alone, lit, while the text crawls and a line sweeps across the text card once per token. | The 413-token prompt of `scripts/record-prompt.txt`, temperature 1.0, top-k 40, a fresh continuation every 600 tokens. This one generation runs through step 4. |
| Step 1 | The whole page stays in frame with the text and the number lit. The step is lifted, a pointer presses "Cache keys and values" and "Last-position logits only", and the text takes off in view. | |
| Step 2 | The same shot for `blocked` and `split`, then the camera goes close on the number and the gauge, with everything else hidden. | |
| Step 3 | Fast layernorm and attention, then the close shot again. | |
| Why it stops here | The close shot holds on the gauge. No switch. | |
| Step 4 | `fp16`, then `int8-mixed`. In the close shot the bar falls while the number rises: the bar keeps a pale trace of where it stood, and the line under it reads "247 MB of weights read per token, was 494". | |
| Step 5, text that repeats | A new generation; speculative decoding is switched on three seconds in, with the text in frame as the tint appears. | The benchmark's `code` workload: getters and setters, decoded greedily, which GPT-2 small goes on writing for as long as it is left to. |
| Step 5, prose | A new generation with speculative decoding still on: the whole page, every step on. | The first prompt again, seed 7. |
| End card | The baseline and the last step's tokens/sec, their ratio, the rate on the repeating text, and the conditions in small print. | Nothing. |

![The naive baseline: the text and the number lit, the rest dimmed, and the line that sweeps across the text card once per token](demo/demo-baseline.png)

![Step 1: the whole page in frame, the KV cache step lifted, the tour's pointer on its second switch](demo/demo-switch.png)

![After the switch: the text streaming, tokens per second with the faster tag, and the before and after figures beside the narration](demo/demo-number.png)

![The gauge beat: the camera close on the number and the memory bandwidth gauge](demo/demo-gauge.png)

![Step 4 at int8-mixed: the pale part of the bar is where it stood at fp32, and the line under it says what a token reads now and read before](demo/demo-precision.png)

![Speculative decoding on code: accepted drafts tinted in the text, and the speculative figures under the number](demo/demo-speculative-code.png)

![The end card, with the run's own numbers and its conditions in small print](demo/demo-end.png)

Three things in it are worth knowing:

- **Every number is measured while it plays.** The tour keeps the median tokens/sec of each step and the end card is built from them. Nothing on the card is typed in. The machine's name, memory, and power state cannot be read by a page, so `pnpm record` reads them (`sysctl`, `system_profiler`, `pmset`) and passes them in the `conditions` query parameter; without it the card names the GPU adapter and the browser only. A recording made with a load average of 4 or more says so on the card.
- **Two presses can share one before and after.** Step 1 presses two switches a second apart. The figures beside the narration compare with the rate before the first of them, not the half second between the two.
- **Nothing is cropped at the edge of a shot.** There are three shots: the whole page, the whole page with the text and the number lit, and a close shot on the number and the gauge at 2.1 times. The close shot hides the rest of the page instead of dimming it, so no slice of the text card is left at the frame's edge. A switch is flipped in the whole-page shot: the step is drawn 1.3 times larger and the other steps fade.
- **The end card is clean until the pointer moves.** "Back to the demo" appears when the pointer moves over the card or the button takes focus; Escape closes the card too.
- **The camera is the page.** It is a CSS `transform` on the part of the page under the narration, the spotlight is `opacity`, and the pointer is an element the tour moves. Measured in a visible window with everything on: 222 and 245 tokens/sec wide, 225 and 244 zoomed, 236 and 239 dimmed, 241 and 242 with both (two rounds, 5 seconds each, on a loaded machine; `docs/demo/page-old-new.log`). The chart is drawn at 1.6 times the screen's pixels so it stays sharp when the camera is close.

## The look, and why

- **Two heroes.** The text and the number are the two largest things and sit side by side at the top. The gauge and the chart sit under the number as its explanation. The controls are the smallest row, at the bottom, in the order of the story.
- **One sentence at a time.** Everything the old page explained in always-on captions is either the narration line, said when it applies, or in the drawer.
- **One look.** A warm paper background, near-black ink, and one clay accent that means "on" or "this just changed": a switch that is on, a step that has been taken, the gauge bar, the chart line, the faster tag, an accepted draft. Grey means the baseline. The narration and the model's text are in the system serif (New York on a Mac), everything else in the system sans, numbers with tabular figures so they do not jitter. No font or image is downloaded and the page makes no request beyond its own files and the weights.
- **One stylesheet,** `src/pages/style.css`, for this page and for Compare and Benchmark, whose content is unchanged.

The page before the redesign, in the same 1920 x 1080 frame, for comparison (everything on, the same engine):

![The first demo page: a settings column on the left, tiles, the gauge with its paragraphs, the chart, and the generated text at the bottom](demo/first-page/before-1920x1080.png)

## What a switch does in the middle of a generation

Before the first prompt the page compiles every pipeline and runs each once, in 18 settings (three prompt kernels by two token kernels by two layernorm-and-attention settings at fp32, then the three quantized precisions by the same two settings), and keeps every precision's weights on the GPU: 869 MB in all, where fp32 alone is 498 MB. On this Mac, with the weights served from local disk, the page is ready about 4 seconds after it opens. After that a switch has nothing to compile and nothing to quantize.

A switch is applied after the token in flight. Every one of them is live; none waits for the next run.

| Switch | What the next token does | Cost |
| --- | --- | --- |
| KV cache on | One prefill over the text so far fills the cache; after that each token runs one row. | One prefill: 257 ms for 477 tokens with the naive matmul in the recorded run. |
| KV cache off | Reruns the whole text, as every token after it will. | None. |
| Logits for the last position only | Skips the output head for every row but the last. No effect with the cache on, which computes one row anyway. | None. |
| Matmul for the prompt | With the cache on, refills the cache with one prefill using the new kernel. The cached keys and values would still be valid; the refill is on purpose, because the prefill is the only pass this kernel takes part in once the cache is on, so this is how the change shows. The prefill figure under the number shows the new time. | One prefill. |
| Matmul for each new token | Uses the new kernel. The cache is kept. | None. |
| Fast layernorm and attention | Uses the new kernels. The cache is kept. | None. |
| Speculative decoding | Before each decode pass the drafter is asked for a guess. With one, the pass runs the last token and the guess, keeps what the model agrees with, and rolls the cache back to that. With none, the pass is the ordinary one-token step. The cache is kept. | None to switch. A pass with drafts costs more than a one-token pass and pays only if enough of them are right ([stage 5](stage5.md)). |
| Weight precision | Refills the cache with one prefill, because keys and values computed from fp32 weights are not the ones int8 weights give. | One prefill, 18 to 25 ms for 256 tokens with everything on. |

**Where the engine refuses a combination.** fp16 and int8 weights are read only by the `blocked` and `split` kernels. While an older kernel is selected the three quantized precision buttons are disabled and the note in the step says which kernels they need. Choosing an older kernel while the weights are quantized sets the weights back to fp32 and the narration says so.

Speculative decoding needs the KV cache, since a draft is checked by a cached pass. With the cache off its switch is disabled and the note in the step says why; turning the cache off while it is on turns it off and the narration says so.

**When the context is full.** GPT-2 holds 1,024 tokens, and with everything on that is three seconds of text. The page keeps the most recent 256 tokens, runs them as a new prompt (one prefill, about 25 ms), and goes on. GPT-2's positions are absolute, so the kept tokens are processed again from position 0. The page also does not stop at the end-of-text token, unless fresh continuations are on, when that token starts the next one.

## The gauge

**Definition, as the page states it:** GB/s = bytes of weights the matmuls read for one token (each matrix once, at the current precision) ÷ the GPU time those matmuls took.

- **The bytes** are the 49 weight matrices a pass multiplies by: four per block and the token table for the output head. 494 MB at fp32, 247 MB at fp16, 124 MB at int8, 162 MB at int8-mixed (`matmulWeightBytes` in `src/engine/bandwidth.ts`).
- **The time** is the sum of those matmul dispatches' GPU time from timestamp queries, taken on one decode pass in 8, starting with the first decode pass after a switch, and averaged over the last 6 timed passes.
- **The scale** runs to 300 GB/s with a mark at 252 GB/s, the fastest this GPU was measured to read (`pnpm bench --mode roofline`, [stage 3](stage3.md)). Apple's figure of 273 GB/s, quoted, not verified, is given in the drawer.
- **The whole-token figure,** in the drawer, is the second figure: all the weights one token reads (`weightBytesPerToken`, 495 MB at fp32) times the tokens/sec right now. It is the Benchmark page's "weights read: GB/s" row, computed by the same function.

It agrees with the Benchmark page's breakdown for the same settings (KV cache, `blocked`, `split`, fast kernels):

| Matmuls, GB/s | fp32 | fp16 | int8 | int8-mixed |
| --- | ---: | ---: | ---: | ---: |
| Benchmark breakdown ([stage 4](stage4.md)) | 221 | 177 | 103 | 138 |
| The page, in the recorded run | 220 | 178 | 102 | 138 |

The whole-token figure depends on the token rate, and so on the context length. The Benchmark breakdown gives 137 GB/s at 16 cached positions falling to 124 at 980 for fp32 (rerun on 2026-11-27 after the page was built); the page showed 122 GB/s in the recorded run, where the context cycles between 256 and 1,024 tokens and the recorder is running.

**The sentence about the gauge in the drawer follows the settings.** The one that matters most: with fp16 or int8 weights the tokens/sec go up and the GB/s go down, and the caption says so when it happens ("Fewer bytes per token (124 MB), so tokens/sec went up, but GB/s went down: the matmuls no longer wait for memory. They are busy turning each stored weight into a number."). At fp32 with everything on the bar sits at 87 to 88% of the measured peak; at int8 it is at 41%.

**Timestamps in ordinary Chrome.** Started without `--enable-webgpu-developer-features` (or `--enable-unsafe-webgpu`, which the project's scripts pass), Chrome coarsens GPU timestamps: every kernel's duration came out as a multiple of about 0.066 ms, where a one-row matmul dispatch takes 0.01 to 0.6 ms. The page detects this (every duration in a pass is a multiple of one large step), averages over 24 timed passes in place of 6, and says so in the definition line. Measured that way the fp32 figure read 215 and 217 GB/s in the two readings taken at full speed, against 216 to 220 with exact timestamps. Where a browser has no `timestamp-query` at all the bar shows the whole-token figure and the definition line says that.

## What the recordings measured

**The recording of the tour** (`docs/demo/demo-run.json`; 2026-11-27, 92.4 seconds, Chrome 158.0.8127.37 in a visible window, the page at 1280 x 720 at 1.5 device pixels per pixel, captured at 1920 x 1080). MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB, on AC power with Low Power Mode off and no other jobs running (load average 3.2 when it began). Its int8-mixed rate is 15% under the first page's recording, in three takes in a row (247, 262, 265); why was not investigated. The tour measures each step for the few seconds after its switch, and these are the page's numbers, not benchmark numbers.

| Step | Median tokens/sec in this recording | The first page's recording, quiet machine on AC |
| --- | ---: | ---: |
| naive baseline | 2.8 | 3.1 |
| KV cache and last-position logits | 34.0 | 34.7 |
| blocked and split matmuls | 74.6 | 80.0 |
| fast layernorm and attention | 206 | 224.3 |
| fp16 weights | 244 | 290.8 |
| int8-mixed weights | 265 | 313.0 |
| code, speculative decoding off | 259 | 324 (sampled code) |
| code, speculative decoding on | 892 | 858 (sampled code) |
| prose, speculative decoding on | 270 | 324.1 |

On the prose the recording's own comparison read 0.79x against one token per pass, at 1.02 tokens per pass. An earlier take the same day, with six CPU jobs from other work running, read 1.6, 32, 69, 133, 153, 160, then 185 and 583 on code and 171 on prose.

**The transcript.** `demo-run.json` holds the prompt and every token the page wrote in each beat of the recording, so the text in the video can be read: GPT-2 writes what it writes, and a video is shown to people. `pnpm record` saves it for every take. **Music** is added afterwards by `pnpm score`; [music.md](demo/music.md) has the two tracks, their licenses, and the measured loudness.

### The page stays smooth while the model is slow

The first recording of the tour looked like a broken video for its first 20 seconds. Counting the frames that differ from the one before (ffmpeg's `mpdecimate`), it showed 3.0 distinct frames a second in the baseline beat and 8.3 in step 1, against 15 to 18 in every later beat.

What stalled was the page, not the recorder. A pass is one command buffer, and without the cache it runs every row of the text through every layer: about a second of GPU work on that machine. Until it finished the browser could not draw. The page's own animation frames came 5 a second with pauses of 0.8 to 0.9 seconds, and an element animated by the compositor alone reached the capture 3 to 5 times a second, so neither the pointer nor the camera could move.

The page now hands a slow pass over many rows to the GPU six kernels at a time and waits for each piece (`kernelsPerSubmit`, [below](#engine-changes-behind-the-page)). One kernel at a time is no smoother, and forty at a time is visibly worse. One pause per token is left, of about a quarter of a second on that machine: the logits of every row are one kernel, and a kernel cannot be interrupted. The tour starts its moves just after a token for that reason.

| Distinct frames per second, of the video's 30 | First recording | This recording |
| --- | ---: | ---: |
| title card (still by design) | 4.2 | 4.5 |
| naive baseline | 3.0 | 22.3 |
| step 1, KV cache | 8.3 | 16.2 |
| step 2, matmul kernels | 16.6 | 19.0 |
| step 3, layernorm and attention | 17.8 | 18.9 |
| the gauge (close shot) | 12.5 | 10.3 |
| step 4, smaller weights | 18.0 | 18.5 |
| step 5 on code | 16.0 | 15.8 |
| step 5 on prose | 15.2 | 15.0 |

By 10-second window the first recording had 40 and 54 distinct frames in its first two windows and 144 to 182 after; this one has 143 and 190, then 141 to 199. The page updates its numbers 10 times a second and its chart 5, so a close shot with no text in it tops out near 11; streaming text and the sweeping line account for the rest.

**What it costs.** With the option off and on in turn, six pairs of nine-token runs on the 413-token prompt in a visible window gave medians of 2.44 and 2.39 tokens/sec for the naive baseline: 2%. Under heavier load earlier the same day, five kernels at a time cost 11% (1.65 against 1.47, three pairs). The page drawing at all is most of that: the waits themselves are about a millisecond each. Fast passes are not split (a pass under 150 ms goes whole, since splitting an all-kernels prefill took it from 66 ms to 164 ms when every kernel was its own piece), and one-row passes never are. The switch is "Keep the page drawing during slow passes" under Details; the tour always uses it, and the baseline rate on its end card is the rate with it on.

**The recorder checks its own take.** `pnpm record` prints the table above for the take it just made, writes it to `demo-run.json`, and fails the take when a beat with the model running shows less than half the typical beat's distinct frames.

**The redesign did not slow the page.** The old page (commit `f1bb852`) and the new one were run in turn, headless and in a visible window, twice, with everything on at int8-mixed: 10 seconds of the benchmark's code prompt and prose prompt at temperature 0.8, speculative decoding off and on. AC power, Low Power Mode off, but with other jobs loading the CPU, so the level is about 30% under the quiet-machine level and only the comparison counts.

| Decode tokens/sec, two rounds | Code, off | Code, on | Prose, off | Prose, on |
| --- | ---: | ---: | ---: | ---: |
| Old page, headless | 233, 236 | 562, 510 | 233, 240 | 319, 301 |
| New page, headless | 230, 237 | 591, 508 | 231, 237 | 323, 301 |
| Old page, visible window | 221, 222 | 554, 510 | 219, 225 | 282, 285 |
| New page, visible window | 234, 221 | 521, 508 | 233, 221 | 302, 287 |

The new page in a visible window is within 6% of the old page in a visible window in every cell (it is ahead in most), and within 7% of the new page headless, except one round of code with drafting on (521 against 591), where the old page's two rounds also differ by 10%. On a quiet machine the old page read 325 in a visible window against 333 headless ([stage 5](stage5.md#on-the-page)); that pair has not been repeated for the new page on a quiet machine.

### The first page's recorded run

The rest of this section describes the recording of the page as it was before the redesign (`docs/demo/first-page/`): the same engine, the same switches, and the project's quiet-machine page numbers.

That recording (112 seconds) has two generations. The first is 13,990 tokens in 88 seconds from a 413-token prompt (`scripts/record-prompt.txt`), temperature 1.0, top-k 40, seed 1, starting on the naive baseline with each switch flipped in the order the project built them, ending on speculative decoding. Tokens/sec is the median of the page's ten-a-second readings between one switch and the next, with the lowest and highest in brackets; the gauge and prefill columns are what the page showed 1.2 seconds before the next switch.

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

**Conditions.** MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB, on AC power with Low Power Mode off (`pmset` read just before), 2026-11-27, Chrome 158.0.8127.37 in a visible window, adapter `apple / metal-3`, the page at 1280 x 1040 at 2x with Chrome's screencast capturing it at 1920 x 1560. The same numbers are in `docs/demo/first-page/demo-run.json` and `docs/stage5/speculation-run.json`.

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

- **`kernelsPerSubmit`, added for the tour** (commit `d0da92c`). A pass can be submitted a few kernels at a time, waiting for each piece, so the browser can draw during a slow one. The kernels, their order, and their buffers are the same. `generate` passes it on for passes over more than one row and reads it before every pass. No benchmark and no other comparison path sets it.

No kernel changed in the demo stage. Stage 5 later changed `softmax_parallel` and added `extend(..., { everyRow })` and `rollback`; see [stage5.md](stage5.md).

## Checking that switching is safe

`pnpm compare` ends with two checks ([correctness](correctness.md)): a greedy fp32 run with nine switches at fixed token positions produces the same 64 tokens as the plain greedy run and as PyTorch, and a run that changes precision every 16 tokens matches, stretch by stretch, a fresh run at that precision from the same text. A third check covers split passes: a 131-token pass submitted six kernels at a time, and one at a time, gives the same 50,257 logits bit for bit as the pass submitted whole, for the naive baseline without the cache and for a cache prefill with every kernel at fp32 and at int8-mixed.
