# Stage 5: speculative decoding with an n-gram drafter

Part of [gpt2-webgpu](../README.md). File paths in this document are relative to the repository root.

![What a cached pass costs by its number of rows, and decode speed with drafting on against off for each workload](stage5/speculative.png)

The idea: a cheap drafter guesses the next few tokens, and the model checks the whole guess in one pass over the KV cache. The tokens it would have produced itself are kept, the first one it would not have is replaced by its own, and the cache is rolled back to what was kept. The text does not change; only the number of passes does. There is no second model here. The drafter copies: it finds where the last few tokens occurred before in the text so far and proposes what followed them.

The prediction going in was that decode is memory-bound, so extra rows in a pass should be nearly free until arithmetic takes over. **That was wrong for the kernels this engine has,** and it sets the size of everything below.

## The result

On a MacBook Pro with an Apple M4 Pro (16-core GPU, 24 GB), AC power, Low Power Mode off, headless Chrome 158.0.8127.37, everything else on (KV cache, `blocked` and `split` matmuls, fast layernorm and attention). 256 new tokens, decode tokens/sec with drafting off and on in the same session, median of 3 runs each, alternating:

| Workload | Draft tokens accepted | Tokens per pass | fp32 off → on | fp16 off → on | int8-mixed off → on |
| --- | ---: | ---: | ---: | ---: | ---: |
| `code`: getters and setters, greedy | 195 of 253 (77%) | 4.25 | 284 → 584 (2.05x) | 362 → 654 (1.81x) | 397 → 665 (1.68x) |
| `list`: a week's weather, greedy | 108 of 189 (57%) | 1.73 | 269 → 360 (1.34x) | 364 → 443 (1.22x) | 392 → 459 (1.17x) |
| `code-sampled`: the code prompt at temperature 0.8 | 165 of 224 (74%) | 2.83 | 272 → 474 (1.74x) | 349 → 458 (1.31x) | 380 → 436 (1.15x) |
| `prose`: ordinary prose at temperature 0.8 | 7 of 17 (41%) | 1.03 | 270 → 274 (1.02x) | 350 → 348 (0.99x) | 378 → 376 (0.99x) |
| `loop`: GPT-2's own greedy loop | 226 of 228 (99%) | 8.79 | 282 → 795 (2.82x) | 366 → 899 (2.46x) | 399 → 905 (2.27x) |

The acceptance and tokens-per-pass columns are the fp32 run's; the sampled workloads produce different text at each precision (fp16 `code-sampled`: 132 of 211; int8-mixed: 94 of 157). Every run produced the same tokens with drafting on as with it off.

**It helps where the text repeats itself and does nothing where it does not.** On code with a repeated shape it is 1.7x to 2.1x. On GPT-2 small's own repetition it is 2.3x to 2.8x, which is the fastest this project has run: 905 tokens/sec over 256 tokens, and 951 over 3,000. On ordinary prose the drafter rarely finds anything to copy (17 draft tokens in 255) and the speed is unchanged within 2%. And the gain shrinks as the weights get smaller, for a reason the cost model below explains.

## What was built

- **The loop** (`src/engine/generate.ts`), independent of the drafter. Before each decode pass it asks the drafter for up to k tokens. With a draft, it runs one cached pass over the last emitted token and the draft, samples row by row, accepts draft tokens while each equals the token just sampled, emits the model's own token at the first that does not, and calls `engine.rollback` to the kept length. With no draft it runs the ordinary one-token step, so a drafter with nothing to say costs a hash lookup.
- **The engine side** (`src/engine/engine.ts`): `extend(tokens, { everyRow: true })` runs a cached pass in which every row goes through the kernels a one-token step uses and the output head runs on every row; it returns all rows' logits (at most 32 rows, a 6.4 MB readback buffer). `rollback(length)` shortens the cache; rows past the new length are overwritten by the next pass.
- **The drafter** (`src/engine/speculate.ts`): `NgramDrafter` behind a two-method `Drafter` interface (`observe(token)`, `propose(max)`), so another drafter can replace it without touching the loop. It also holds the draft-length policy and `replay`, which computes from a recorded token stream exactly what the loop would have done on it.
- **A runtime switch** on the demo page, live like the others, with accepted and rejected drafts coloured as they stream and three live numbers ([demo.md](demo.md)).
- **Measurements:** `pnpm bench --mode passes` (the cost model), `pnpm bench --mode speculate` (the workloads of `src/bench/workloads.ts`), and `pnpm tune` (the drafter's settings, by replay).

Speculative decoding needs the KV cache: a draft is checked by a cached pass. Without the cache the loop never drafts and the page disables the switch.

## What a pass costs, and when a draft breaks even

`pnpm bench --mode passes`: one cached pass over 1, 2, 3, 5, 9, and 17 rows, 128 positions already in the cache, median wall-clock ms of 15 passes after 3 untimed, from starting the pass to holding an argmax for every row whose logits were read back. "verify" is the pass the loop runs. The "many-row" columns use the engine's many-row kernels with that matmul and compute logits for every row, which is what a verify pass could cost if it did not have to round exactly as a one-token step does.

| Rows | fp32 verify | many-row `split` | many-row `blocked` | many-row `tiled` | fp16 verify | fp16 many-row `blocked` | int8-mixed verify |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.3 | 3.3 | 3.3 | 3.4 | 2.5 | 2.6 | 2.3 |
| 2 | 3.9 | 4.3 | 8.6 | 12.2 | 3.3 | 8.0 | 3.2 |
| 3 | 4.8 | 5.1 | 8.6 | 12.2 | 4.3 | 8.0 | 4.2 |
| 5 | 6.7 | 6.9 | 8.7 | 12.3 | 6.1 | 8.0 | 6.0 |
| 9 | 10.6 | 10.4 | 8.7 | 12.3 | 9.6 | 8.1 | 9.4 |
| 17 | 18.4 | 17.5 | 9.4 | 12.5 | 16.8 | 8.6 | 16.4 |

(One row is the same pass in every column; the columns differ by the timer's 0.1 ms.) With 768 positions cached the verify pass is 3.7, 4.2, 5.1, 7.2, 11.3, 19.5 ms at fp32 and the many-row kernels are slower than at 128, because the many-row attention kernels cost more per cached position than the cached one-row ones (many-row `split` over 2 rows: 6.7 ms against 4.2).

**Extra rows are not nearly free.** GPU time in the matmuls of the verify pass, from timestamp queries:

| Rows | fp32 | fp16 | int8-mixed |
| ---: | ---: | ---: | ---: |
| 1 | 2.29 ms | 1.39 | 1.18 |
| 2 | 2.75 | 2.18 | 2.06 |
| 3 | 3.49 | 3.04 | 2.95 |
| 5 | 5.30 | 4.72 | 4.65 |
| 9 | 8.79 | 7.72 | 7.64 |
| 17 | 15.90 | 13.81 | 13.83 |

The first row's time follows the bytes read (2.29, 1.39, 1.18 ms): that row is memory-bound, as stage 4 found. From the third row on, each further row costs 0.75 to 0.9 ms of matmul time at every precision. A cost that does not move when the weights shrink is not memory. So arithmetic takes over at the second or third row, not somewhere past the eighth: at fp32 the second row adds 0.46 ms and the later ones 0.9 ms each, 40% of the first; at fp16 the second already adds 0.8 ms, 57% of the first. The reason is in how `split` is built: 64 threads share one output of one row, and each row is its own set of workgroups, so nothing read or set up for one row is reused for the next. That the per-row cost is the workgroups' and not the multiply-adds' is an inference from the numbers; it was not isolated.

**Which existing kernel for which row count.** Up to 5 rows the one-row kernels over every row are the fastest thing the engine has, at both cache lengths. At 9 rows `blocked` wins at a short context (8.7 ms against 10.6 at fp32, 8.1 against 9.6 at fp16) and ties at 768 cached positions, and at 17 it wins everywhere. It is nearly flat: 2 rows cost 8.6 ms and 17 cost 9.4, so its rows cost 0.05 ms each after a fixed 8.6 ms. `tiled` is never best. The loop uses the one-row kernels at every row count, because they are what makes the output identical (next section). With drafts of at most 16 tokens that costs up to 2x against `blocked` at 17 rows, on passes that only happen after 15 draft tokens in a row were right.

**A new kernel would be needed** to make speculation pay well, and was not written (out of scope for this stage). The two kernels show the two halves of it: `split` reads the weights at 87% of the memory peak and pays 0.9 ms per extra row; `blocked` pays 0.05 ms per extra row and takes 8.6 ms to get through the weights. A kernel that shared each block of outputs among 64 threads and carried several rows per load would have neither cost. If it reached 3.3 ms plus 0.1 to 0.3 ms per row, a pass with 8 drafts would cost 4 to 6 ms and not 10.6, and a fully accepted draft would run at about 1,500 to 2,200 tokens/sec at fp32 where the measured one runs at 850. That is an estimate from two measured kernels, not a measurement. Such a kernel would also have to produce each row's logits bit for bit as the one-row kernel does, or the guarantee below would need a different argument.

**Break-even.** A pass with k drafts costs c(k+1) / c(1) one-token passes and emits one token plus the accepted drafts, so it pays when more than c(k+1) / c(1) − 1 drafts are accepted on average. If each draft token is right with probability p independently, the pass emits 1 + p + … + p^k tokens, and the p at which that equals the cost ratio is:

| Draft tokens k | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cost in one-token passes, fp32 | 1.18 | 1.45 | 2.03 | 3.21 | 5.58 |
| Break-even p, fp32 | 18% | 34% | 53% | 70% | 83% |
| Cost, fp16 | 1.32 | 1.72 | 2.44 | 3.84 | 6.72 |
| Break-even p, fp16 | 32% | 48% | 63% | 76% | 86% |
| Cost, int8-mixed | 1.39 | 1.83 | 2.61 | 4.09 | 7.13 |
| Break-even p, int8-mixed | 39% | 54% | 67% | 78% | 87% |

So the most speculation can give with these kernels, every draft right, is 9 tokens for the price of 3.2 at fp32 (2.8x) and of 4.1 at int8-mixed (2.2x). With 16 drafts it is 17 tokens for the price of 5.6 (3.0x) and of 7.1 (2.4x). The smaller the weights, the cheaper the one-token pass and the more an extra row costs beside it: stage 4's gain and this stage's gain come out of the same budget.

## Lossless: the guarantee, and two divergences found

**The claim.** With drafting on, every emitted token is the token generation without drafting emits, for greedy decoding and for seeded sampling.

**Why it holds.** Three things have to be true.

1. *A row of a verify pass has the same logits, bit for bit, as that row in a one-token pass.* The verify pass does not use the many-row kernels, whose sums are grouped differently. It runs every row through the one-row form of every step, and in each of those kernels a row's arithmetic depends only on that row's inputs and its own position. This is the "same kernel path" option, chosen over a bound on the difference, because a bound still leaves the near-ties to deal with.
2. *The same random numbers reach the same tokens.* The sampler draws one number per emitted token, in order. Row r is sampled only if every draft before it was accepted, so the i-th emitted token uses the i-th number with drafting on and off. Sampling runs on the CPU from the logits, the same code either way. A draft token is accepted only if it is the token just sampled.
3. *The same context.* A draft is never long enough for a pass to emit a token that generation without drafting would produce only after the 1,024-token context filled and slid.

**Divergence 1: the fast softmax kernel did not satisfy (1).** `softmax_parallel` gives each row to 64 threads, each taking a slice of the row. It cut the slices by the pass's total length (cached positions plus all new rows), not by the row's own visible length. Row r of a verify pass and the same row in a one-token pass could therefore be cut differently, adding the same exponentials in a different grouping. With the old kernel, the row check below fails in 16 of 30 cases: every case with the fast attention kernels whose rows cross a multiple of 64 positions, at every precision and with every one-row matmul. 54% to 91% of the logits in those cases differ, by at most 1.83e-4 ([stage5/rows-with-old-softmax.txt](stage5/rows-with-old-softmax.txt)). No token changed in the test generations, whose smallest gap between the top two logits is 0.078, but a closer tie could have flipped. **The kernel was changed, not the check:** it now slices and sums only the row's own visible scores and writes zeros for the masked ones, so a row's arithmetic no longer depends on what else is in the pass. This is a change to an existing kernel. One-row passes are unchanged bit for bit. Many-row passes (prefill) now round differently than before; they pass the comparison with PyTorch as before, and a 1,000-token prefill measures 88.7 ms at fp32 and 71.4 ms at fp16 against 90.9 and 73.8 in stage 4, so nothing published moved.

**Divergence 2: a draft that ran across the end of the context broke (3).** The first version of the loop let a pass use the last free position of the context for a draft row. Its logits are for the token that, without drafting, is produced after the context slides to its most recent 256 tokens: a different context. The 256-token checks never reach the end of the context and did not see it. The 3,000-token benchmark, which asserts identical tokens, did (`code-sampled`: "same tokens: NO"). The loop now stops a draft one row short of the last position, and `pnpm compare` has a check that fails on the old loop (1,278 of 2,200 tokens identical) and passes on the new one.

**What `pnpm compare` now checks** ([stage5/compare.log](stage5/compare.log)), each a hard failure:

- *Rows.* A pass over 9 rows after 60 cached positions, 17 after 100, and 5 after 126, against each of those rows in a one-token pass of its own, every logit compared for exact equality: with each of the five one-row matmul kernels and the fast layernorm and attention kernels, with the naive kernels throughout, with `blocked` / `split` and the naive others, and at fp16, int8, and int8-mixed. 30 cases, 15,579,670 logits, none different.
- *Greedy against PyTorch,* drafting off and on, with the fast kernels and with the naive ones: the 64-token reference (46 of 48 drafts accepted, 1 rejection, 54 tokens after it) and two new 96-token references from `python/dump_speculative.py` chosen so that drafts are both accepted and rejected (`forecast`: 31 of 66 accepted, 14 rejections; `code`: 59 of 89, 8 rejections). All match PyTorch and each other, 64 / 64 and 96 / 96. Every rejection is a cache rollback followed by tokens that have to be right.
- *Seeded sampling,* temperature 0.8, top-k 40, seed 1, 160 tokens on both prompts at fp32, fp16, int8, and int8-mixed, drafting off against on: 160 / 160 in all eight, with 15 to 23 rejections in each.
- *Past the end of the context:* 2,200 sampled tokens with the context sliding twice, drafting off against on: 2,200 / 2,200, with 1,935 of 2,094 drafts accepted.

The check requires that drafts were both accepted and rejected and that text continued after a rollback, so it cannot pass by never drafting. `pnpm bench --mode speculate` asserts identical tokens in every run it times and exits non-zero otherwise.

**What is not covered.** The guarantee is for this engine against itself on one GPU. Bit-equality of rows was tested on the M4 Pro's Metal backend; another GPU's compiler could reorder a sum differently in the one-row kernel when it is dispatched over several rows, and the row check is what would show that. Options changed in the middle of a run with drafting on are exercised on the page, not in `pnpm compare`.

## The drafter, and what was tried

**What it does.** It keeps every token of the text so far (prompt and output) and an index from each run of 3 consecutive tokens to the places it occurred. To propose, it looks up the last 3 tokens, compares up to 8 of the most recent earlier occurrences, takes the one whose preceding tokens agree with the present text furthest back (up to 16 tokens; the most recent among equals), and copies what followed it. The copy may run into the draft itself, so a text repeating with a short period is continued for as long as asked.

**Draft length.** Start at 1 draft token. After a pass in which every draft was accepted, double, up to 16. After any rejection, back to 1.

**How it was tuned.** Because the output does not depend on the drafter, any setting can be evaluated on a recorded token stream without the GPU: `replay` gives the passes, and the cost table above prices them. `pnpm tune` prints the predicted speedup for every combination of shortest match (1 to 4 tokens), tie-breaking (most recent occurrence, or longest match among the last 8), and 16 draft-length policies, on each workload ([stage5/tuning.txt](stage5/tuning.txt) for the 256-token runs at fp32; the `tuning-long-*` files for 3,000-token runs at fp32 and int8-mixed). The prediction was checked against real runs: for a fixed draft of 8 with a 2-token match it predicted 1.92x, 1.53x, 1.56x, 0.76x, 2.60x on the five workloads and the GPU measured 2.02x, 1.52x, 1.59x, 0.79x, 2.74x ([stage5/speculate-fixed8.log](stage5/speculate-fixed8.log)); for the final settings it predicts 2.00x, 1.34x, 1.72x, 1.01x, 2.73x against the measured 2.05x, 1.34x, 1.74x, 1.02x, 2.82x. `pnpm bench --mode speculate` also checks that each real run's passes are exactly the replayed ones.

What the grid showed (256-token runs, fp32 cost, predicted):

| Setting | code | list | code-sampled | prose | loop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3-token match, longest of 8, adaptive 1 to 16 (**chosen**) | 2.00x | 1.34x | 1.72x | 1.01x | 2.73x |
| the same with the most recent occurrence only | 1.43x | 1.34x | 1.46x | 1.01x | 2.73x |
| 2-token match, longest of 8, adaptive 1 to 16 | 1.95x | 1.48x | 1.71x | 0.99x | 2.78x |
| 3-token match, adaptive 2 to 8 | 2.02x | 1.37x | 1.66x | 1.00x | 2.61x |
| 3-token match, always 4 drafts | 2.00x | 1.47x | 1.76x | 1.00x | 2.32x |
| 3-token match, always 8 drafts | 1.94x | 1.39x | 1.61x | 0.96x | 2.58x |
| 3-token match, always 16 drafts | 1.51x | 0.93x | 1.15x | 0.90x | 2.69x |
| the chosen drafter with the best draft length in hindsight | 2.61x | 1.86x | 2.21x | 1.03x | 2.82x |

- **Tie-breaking matters most.** On code, where the same line recurs after different lines, taking the occurrence with the longest matching history gives 2.00x against 1.43x for the most recent one.
- **Shortest match: 3, to protect prose.** A 2-token match is slightly better on the short runs (`list` 1.48x against 1.34x). But on long prose it fires on common word pairs anywhere in a thousand tokens of text: over 3,000 tokens of prose at temperature 1.0 it made 987 draft tokens and got 133 right, a predicted 0.93x at int8-mixed, and the page measured it (327 → 308 tokens/sec with drafting on). A 3-token match makes 224 drafts on the same text, a predicted 0.99x; measured, 1.00x at fp32 and 0.99x at int8-mixed. It gives up 7% to 10% on `list` and at most 3% elsewhere.
- **Draft length: adaptive beats any fixed length across the workloads.** A fixed 16 is best on the loop and loses on everything else; a fixed 4 is good on the middle three and leaves the loop at 2.3x. Starting at 1 costs little when the first guess is wrong (18% of a pass at fp32) and reaches 16 after 15 right in a row.
- **Tried and dropped:** capping the draft length by the length of the match (six rules, from "no longer than the match" to "twice the match"). None moved the mean over the workloads by more than 3% either way with the adaptive policy on, which is inside the spread between workloads, so the extra setting was not kept.
- **Headroom.** With the draft length chosen in hindsight the same drafter would reach 1.99x where the policy reaches 1.66x (geometric mean over the five). A better policy is worth at most about 20%; a kernel with cheaper rows is worth more.

The settings were chosen on these five workloads and two long runs and are not claimed to be the best in general.

## Long runs, and prose that stops being prose

The page runs for thousands of tokens, past the end of the context. 3,000 new tokens with the context sliding to its most recent 256 (`pnpm bench --mode speculate --tokens 3000 --slide 256 --runs 1`; passes that refill the cache after a slide are not counted as decode, with drafting on or off):

| Workload | Accepted (fp32) | Tokens per pass | fp32 off → on | int8-mixed off → on |
| --- | ---: | ---: | ---: | ---: |
| code | 2,772 of 2,830 (98%) | 13.39 | 253 → 725 (2.87x) | 346 → 803 (2.32x) |
| list | 1,478 of 2,316 (64%) | 1.98 | 251 → 370 (1.48x) | 347 → 429 (1.24x) |
| code-sampled | 2,626 of 2,821 (93%) | 8.11 | 254 → 673 (2.64x) | 356 → 765 (2.15x) |
| prose, temperature 0.8 | 1,221 of 1,756 (70%) | 1.69 | 254 → 348 (1.37x) | 354 → 428 (1.21x) |
| loop | 2,804 of 2,806 (100%) | 15.62 | 264 → 846 (3.21x) | 367 → 951 (2.59x) |
| code-sampled, temperature 1.0 | 1,023 of 1,845 (55%) | 1.52 | 256 → 323 (1.26x) | 355 → 484 (1.36x) |
| prose, temperature 1.0 | 52 of 224 (23%) | 1.02 | 255 → 256 (1.00x) | 352 → 347 (0.99x) |

Two things change with length. Text that repeats settles into repeating exactly, and the gain rises (code 2.05x → 2.87x). And **prose at temperature 0.8 stops being ordinary prose:** within a few thousand tokens GPT-2 small is quoting itself, the drafter starts to hit, and the "prose" row gains 1.37x. That is the third kind of workload turning up inside the second. At temperature 1.0 the text does not fall into repetition, and prose stays at 1.00x with 224 draft tokens in 3,000. The sampled runs are a single run each and a different text at each precision, so the fp32 and int8-mixed columns of those rows are not the same experiment.

## On the page

The switch is "Stage 5 · Speculative decoding" on the demo page; [demo.md](demo.md) describes the colours and the three numbers. **Headed against headless, with the colouring on** (the page, everything on at int8-mixed, 10-second runs, tokens over the time in decode passes, two runs each):

| | Headless | Visible window |
| --- | ---: | ---: |
| code-sampled, drafting off | 333, 332 | 325, 319 |
| code-sampled, drafting on | 799, 796 | 787, 789 |
| prose at 0.8, drafting off | 324, 324 | 317, 316 |
| prose at 0.8, drafting on | 400, 398 | 393, 393 |

A visible window costs 1% to 3% with drafting on, the same as with it off. Colouring adds classes to spans the page already made and removes a rejected draft's span 0.8 s later; it adds no animation, so the page still repaints 10 times a second ([stage5/page-headed-headless.log](stage5/page-headed-headless.log)).

**The two videos** (`pnpm record --scene speculation` and `pnpm record` as they were at this stage; the recorder has since been replaced by one that records the page's guided tour, see [demo.md](demo.md). Visible Chrome 158.0.8127.37, AC power, Low Power Mode off, everything on at int8-mixed, median of the page's ten-a-second readings):

| Video | Text | Off → on, tokens/sec | Draft tokens accepted | Tokens per pass |
| --- | --- | ---: | ---: | ---: |
| `speculation.mp4` | code-sampled (temperature 0.8) | 322 → 850 | 6,628 of 6,783 | 13.12 |
| `speculation.mp4` | prose at temperature 1.0 | 319 → 309 | 123 of 426 | 1.05 |
| `demo.mp4`, the last switch of the long run | the lighthouse prose at temperature 1.0 | 313 → 324 | 422 of 906 | 1.17 |
| `demo.mp4`, second generation | code-sampled (temperature 0.8) | 324 → 858 | 6,617 of 6,772 | 13.10 |

The prose in `speculation.mp4` is sampled at temperature 1.0, not the workload's 0.8. A first take at 0.8 showed 1.23x on "prose" (328 → 404, with a 2-token match at the time), because six seconds in, the text was already repeating itself; at 1.0 the act shows what it is meant to. On that prose drafting costs 3% on the page at int8-mixed: 426 draft tokens, 29% right, where one draft token needs 39% to break even.

## The headline video's text

The demo stage's recording ended on one sentence repeated. The cause is the sampling, not the engine: at temperature 0.8 with top-k 40, GPT-2 small falls into loops within a few thousand tokens, and the recording generates 14,000. The measure used: the share of tokens, in each block of 2,000, equal to the token that followed the most recent earlier occurrence of the three tokens before them. Runs of 12,000 to 16,000 tokens from the lighthouse prompt at fp32, everything on:

| Sampling | Repeated tokens per 2,000-token block |
| --- | --- |
| temperature 0.8, top-k 40, seed 1 (the old recording's settings) | 27% 37% 95% 12% 8% 46% |
| temperature 0.9, top-k 40, seeds 1 and 2 | 12% 37% 69% 50% 10% 10% 14% 3%; 71% 55% 47% 82% 73% 18% 95% 11% |
| temperature 1.0, top-k 40, seeds 1, 2, 3 | 5% 5% 4% 3% 3% 4%; 3% 7% 7% 7% 2% 4% 3% 4%; 2% 12% 2% 2% 1% 3% 3% 4% |
| temperature 1.0, no top-k | 0% to 1%, and not sentences |

Temperature 1.0 with top-k 40 is ordinary sampling with no penalty and nothing PyTorch's reference does not do, and it is what `pnpm record` now uses. In the recording itself, which also switches the weights to fp16 and int8 on the way, the blocks read 5% 5% 5% 15% 55% 36% 21%: the text wanders through subjects, as GPT-2 small does after each end-of-text token, and late in the run it settles into the numbered clauses of a statute for a while. It is not one sentence repeated, and it is not immune either. A structured prompt (a harbour log of dated entries) was also tried; it collapsed harder (30% to 100% per block at 0.8) and was not used.

The headline needs both halves to be honest, so it has both: the last switch of the long run is speculative decoding on that prose (313 → 324 tokens/sec, 1.01x on the page's own comparison), and then the same switch on the code prompt (324 → 858).

## When speculative decoding pays

- **It pays when the text repeats spans of itself or of the prompt,** and by how much depends on how exactly: 1.2x to 1.5x on a list that keeps its frame and changes its contents, 1.7x to 2.9x on code with a repeated shape, 2.3x to 3.2x on a literal loop.
- **It does nothing on ordinary prose,** and with these settings it costs nothing there either: 0.97x to 1.02x in every measurement.
- **It pays less with smaller weights.** fp32 2.05x, fp16 1.81x, int8-mixed 1.68x on the same tokens. Combined, int8-mixed with drafting is still the fastest absolute (665 against 584 tokens/sec on `code`).
- **Its ceiling here is the kernel, not the drafter.** An extra row costs a quarter to a third of a pass. Rows that were nearly free would roughly double the gain on every workload where drafts are accepted.

## What a second model would give, estimated

Not built and not measured. The stage's brief asked for an estimate of GPT-2 small drafting for GPT-2 medium on this GPU.

*GPT-2 medium's cost.* 24 layers, width 1,024: 353 million weights in the matrices a token reads, 1.41 GB at fp32 against small's 0.49 GB. If `split` reads them at the 221 GB/s it reaches on small, the matmuls take 6.4 ms a token; layernorm, attention, and the per-dispatch overhead are per layer and double, to about 2.5 ms. About 9 ms a token, 110 tokens/sec. Small at fp32 is 3.57 ms. So the drafter would cost about 0.4 of the model it drafts for. Both are memory-bound, so the ratio is close to the ratio of their sizes, and that is a poor ratio for speculation: the usual setups have a drafter 10 to 100 times cheaper.

*The arithmetic.* With draft tokens accepted at rate α, k drafts per pass, a drafter costing d target passes per token, and a verify pass costing v(k+1) target passes, the speedup is (1 + α + … + α^k) / (k·d + v(k+1)). Taking v from the fp32 table above (it would be measured on medium, where the first row is a larger share and v is probably somewhat lower):

| | α = 0.6 | α = 0.7 | α = 0.8 |
| --- | ---: | ---: | ---: |
| fp32 small drafting, existing kernels, k = 3 | 0.74x | 0.86x | 1.00x |
| fp32 small drafting, rows free (a new kernel), k = 3 | 0.99x | 1.15x | 1.34x |
| int8-mixed small drafting (d = 0.28), existing kernels, k = 4 | 0.73x | 0.88x | 1.07x |
| int8-mixed small drafting, rows free, k = 4 | 1.09x | 1.31x | 1.59x |

α for small against medium was not measured; 0.6 to 0.8 is an assumption, and finding the real figure needs medium running. **So: with the engine as it stands, small drafting for medium would be between a loss and about 1.1x. With a multi-row kernel and a quantized drafter, 1.1x to 1.6x.** The n-gram drafter costs nothing per token, which is why it can pay at all on this GPU; a model drafter has to earn back 0.28 to 0.4 of a pass for every token it proposes.

*What the engine would need.* The plan is built from the checkpoint's config (layers, width, heads), so 24 layers of width 1,024 with 16 heads should need no new shader; that has not been run, and the loader and the scripts fetch one fixed checkpoint. It would need: the medium checkpoint (1.52 GB download, 1.42 GB on the GPU at fp32, beside small's 0.5 GB and any quantized copies; the laptop has 24 GB shared with the system); a second `Engine` on the same device, which the code allows but nothing has exercised; a PyTorch reference and tolerance table for medium, since nothing is timed here before it is checked (about 2 GB more of reference dumps, on a disk that had about 23 GB free when the project started); an asynchronous `Drafter` (the interface is synchronous, which is all a lookup needs) with its own KV cache and rollback; and, to be worth doing, the multi-row kernel described above. The loop's accept rule would stay as it is, which keeps seeded output identical; it accepts fewer sampled drafts than the rejection-sampling rule from the literature, which keeps the distribution but not the tokens.

## Conditions and data

MacBook Pro, Apple M4 Pro, 16-core GPU, 24 GB unified memory, on AC power with Low Power Mode off (read with `pmset` by `pnpm bench` and written into each result), 2026-11-27, Chrome 158.0.8127.37, adapter `apple / metal-3`. Benchmarks headless; recordings in a visible window. Time is wall-clock around each pass, ending when its logits have been read back and its tokens sampled; `performance.now()` resolves 0.1 ms. GPU times are timestamp queries with `--enable-webgpu-developer-features`.

Under `docs/stage5/`: `passes-headless.json` and `passes.log` (the cost model, three precisions, two cache lengths, with every kernel's GPU time); `speculate-headless.json` and `.log` (the five workloads at three precisions, with every pass and the generated tokens); `speculate-long*` (3,000-token runs); `speculate-fixed8*` (the prediction check); `tuning*.txt`; `compare.log`; `rows-with-old-softmax.txt`; `page-headed-headless.log`; `speculation-run.json` and two screenshots from the short video. `pnpm chart` redraws the chart from these.

Not verified: any GPU but this one; the claim that the per-row cost of `split` is workgroup overhead; everything in the second-model section; and whether a different drafter (for instance one that proposes several candidates) would do better on prose.
