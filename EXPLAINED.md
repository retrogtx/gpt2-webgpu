# GPT-2 on WebGPU, explained

A guide to what this project is and why each step worked, for a reader who has not written a GPU kernel before. Every number is from this repository's own measurements on one machine: a MacBook Pro (Apple M4 Pro, 16-core GPU, 24 GB) in Chrome 158, on AC power. The [README](README.md) and [docs/](docs/) hold the full tables and how each number was measured.

## The one-paragraph version

This is an inference engine: a program that takes a trained model's weights and runs them. The model is GPT-2 small. The engine is written from scratch in TypeScript, and all the math runs on the GPU through hand-written WebGPU compute shaders, inside a browser tab. It started as the simplest version that produces correct text, at about 2 tokens per second over a long generation, and ended at 259 tokens per second with the weights untouched and 360 with them stored in a third of the memory. Nothing about the model changed. Every gain came from finding what the GPU was waiting on and removing that wait.

## What the model does for each token

GPT-2 small has 124 million numbers (weights) and one job: given some text, score every possible next token. Text is split into tokens, roughly word pieces, out of a vocabulary of 50,257.

To produce one token, the engine does a **forward pass**:

1. **Embed.** Look up a 768-number vector for each token and add a vector for its position.
2. **Run 12 identical blocks.** Each block does two things. *Attention* lets every position look back at earlier positions and pull in what is relevant. An *MLP* then transforms each position on its own, widening it to 3,072 numbers and narrowing it back to 768. A *layernorm* rescales the numbers before each of these.
3. **Score.** Multiply the last position's 768 numbers against the token table to get 50,257 scores, and pick a token from them.

Almost all the work is **matrix multiplication** (matmul): each block has four big ones. One token touches every weight in those matrices once, which is 494 MB of data at 4 bytes per weight. That number decides most of what follows.

## How it runs in a browser

WebGPU is the browser's API for running your own programs on the GPU. On a Mac, Chrome translates it to Metal, Apple's GPU API, which plays the role CUDA plays on NVIDIA hardware. You write small programs called **compute shaders** (also called kernels) in a language called WGSL. A kernel is one function that the GPU runs thousands of times at once, each copy (an *invocation*, think "GPU thread") working on a different piece of the output. Writing a fast kernel is mostly deciding what each thread does and what memory it touches.

The engine has a kernel for each operation: embedding lookup, layernorm, matmul, the GELU activation, attention scores, softmax, and so on. A forward pass is 159 kernel launches in a row.

## How the output is known to be correct

Speed means nothing if the output is wrong, and GPU math fails silently: a bug gives plausible-looking garbage. So before any optimization, the project built a **reference**. The same model runs in PyTorch, and the output of every layer is saved, 123 tensors for each of two prompts. The engine's output is compared against all of them, in order, so the first layer that disagrees is the first failing line.

Two details make this check trustworthy:

- **The tolerance is measured, not guessed.** Two correct programs add numbers in different orders and differ by rounding. The reference also runs in 64-bit precision, and a tensor passes when the engine's error is within 10 times the gap between 32-bit and 64-bit PyTorch at that tensor. The engine's worst case is 3.8 times.
- **The check was tested against a known bug.** With one constant deliberately wrong (layernorm epsilon 1e-6 for 1e-5), the generated text stayed identical for 64 tokens, but the layer-by-layer check failed at 117 times tolerance. Looking at the output would have missed it.

It caught a real one on the first run: WGSL's `tanh` is wrong for large inputs on Apple's GPU backend (it returns 0 at 44 and NaN just above), which turned the activation function into NaN.

Every optimization below had to pass this comparison before its speed was measured, and every one is a **switch** beside the naive version, so before and after are measured in the same build. [docs/correctness.md](docs/correctness.md) has the details.

## The journey

### Start: the naive baseline

One GPU thread per output number, 32-bit floats, and no memory of previous work: to add one token, rerun the whole text. A token costs 946 ms near the end of the 1,024-token context. Averaged over 1,000 tokens, that is **2.15 tokens/sec**.

### Step 1: the KV cache (28x at full context)

**The problem.** Generating token 500 reruns positions 1 to 499, which produce exactly what they produced last time.

**The idea.** In attention, each position publishes a *key* and a *value*, and later positions read them. Earlier positions never change, so store their keys and values. A new token then runs one row through the model and reads the stored ones.

**The result.** 946 ms falls to 33 ms per token at full context, and speed stops falling as the text grows. Of the 28x, 21x is the cache. The rest comes from no longer computing scores for positions nobody reads, which was measured separately so the cache would not get credit for it. ([Stage 2](docs/stage2.md))

**What it sets up.** Two different jobs now exist. **Prefill** processes the whole prompt in one pass, many rows at once. **Decode** generates one token at a time, one row. They turn out to be different problems.

### Step 2: two matmul kernels (3.3x prefill, 3.2x decode)

This is the heart of the project.

Each weight takes part in one multiply-add per row. In **decode** there is one row, so the GPU reads 494 MB of weights to do very little arithmetic: the arithmetic would take about 0.1 ms, and reading the weights takes about 2 ms even at full speed. Decode is **memory-bound**: the GPU is waiting on memory. In **prefill** with a 1,000-token prompt, the same weights are each used 1,000 times: reading them takes 1.4 ms and the arithmetic 67 ms. Prefill is **compute-bound**: memory speed is irrelevant.

So one kernel cannot win both.

- **For prefill, `blocked`.** Each GPU thread computes a 4 x 4 block of outputs and keeps the running sums in registers, so every value it loads is reused several times. A 1,000-token prefill goes from 570 ms to 171 ms. The textbook answer, a *tiled* kernel that copies blocks into shared workgroup memory, was built too and only reached 297 ms. It still loads two values for every multiply-add; it just loads them from a different place.
- **For decode, `split`.** The naive kernel gave each output one thread walking a long loop, which left most of the GPU idle and read memory at 26 GB/s. `split` has 64 threads share each output, so the read is spread across the whole memory system: 210 GB/s. Decode goes from 40 to 129 tokens/sec.

**The roofline.** To know how good 210 GB/s is, the project measured the GPU's ceiling: a kernel that does nothing but read a large buffer reaches **252 GB/s**. That is the "roof". Decode's matmuls now sit at 83% of it. This also gives a hard limit anyone can compute: 252 GB/s divided by 0.494 GB per token is about 510 tokens/sec, the most this GPU could decode at 32-bit precision if reading weights were the only cost. ([Stage 3](docs/stage3.md))

### Step 3: layernorm and attention (2.0x decode)

With the matmuls fixed, the profile changed. Layernorm, a trivial operation, was now 49% of a decode step, and attention's softmax grew with the text. They had the same flaw the naive matmul had: a long loop running in a few threads. The same fix, sharing each row across a group of threads, took layernorm from about 3.7 ms to 0.17 ms per token. Decode went from 138 to 280 tokens/sec, and reading weights rose to 63% of a token's time. ([Stage 3b](docs/stage3b.md))

The lesson is general: after the biggest cost is fixed, measure again, because the next one is rarely where you expect.

### Step 4: smaller weights (1.3x to 1.4x)

**The idea.** If decode is limited by reading bytes, store fewer bytes. `fp16` stores each weight in 2 bytes; `int8` stores 1 byte plus a scale per row.

**The prediction, made before building it.** From the profile, halving the bytes could give at most 1.46x and quartering them at most 1.89x.

**The result.** fp16 gave 1.31x (366 tokens/sec, 251 MB). int8 gave only 1.42x (397 tokens/sec, 128 MB).

**Why int8 fell short.** Once the weights are small, memory is no longer the bottleneck. The matmuls' read rate drops from 221 GB/s to 103 GB/s: the GPU is not waiting for bytes any more, it is busy converting and multiplying 123.5 million weights per token. One limit was removed and the next one appeared, which is what a roofline predicts.

**Quality.** fp16 picks the same next token as full precision 99.8% of the time. int8 only 85.6%, and nearly all of that loss comes from one tensor, the token table. Keeping that one table at fp16 (`int8-mixed`) gets 98.0% agreement at the same speed in 166 MB. ([Stage 4](docs/stage4.md))

### Step 5: speculative decoding (up to 3x, only on repetitive text)

**The idea.** Guess the next few tokens cheaply, then have the model check the whole guess in one pass. Keep the tokens it agrees with. The drafter here is not a second model: it finds where the last three tokens appeared earlier in the text and proposes whatever followed.

**The guarantee.** The output is identical with it on or off. This was established by exact comparison, not assumed, and doing so found two real bugs.

**The result.** On code with a repeated shape, 284 to 584 tokens/sec. On ordinary prose, nothing: 270 against 274. It pays exactly as far as the text repeats itself.

**The surprise.** Checking extra tokens was expected to be almost free, since decode is memory-bound and the weights are already being read. It is not: the `split` kernel re-reads every matrix for each row, so each extra token costs a quarter to a third of a pass. A 4-token guess must be more than half right just to break even. ([Stage 5](docs/stage5.md))

## The result in one table

| | Naive | Everything on, 32-bit | Compressed (int8-mixed) |
| --- | ---: | ---: | ---: |
| Decode, averaged over 1,000 tokens | 2.15 tokens/sec | 259 (120x) | 360 (167x) |
| One token near full context | 946 ms | 4.07 ms | 2.97 ms |
| Prefill, 1,000-token prompt | 801 ms | 90.9 ms | 73.8 ms at fp16 |
| Weights on the GPU | 498 MB | 498 MB | 166 MB |

## The five ideas to take away

1. **Know which resource you are waiting on.** Decode waits on memory; prefill waits on arithmetic. Every decision follows from that.
2. **Arithmetic intensity decides it.** One row uses each weight once (memory-bound). A thousand rows use each weight a thousand times (compute-bound).
3. **Measure the roof.** Without the 252 GB/s ceiling, "210 GB/s" is just a number. With it, you know you are at 83% and where the remaining 17% is.
4. **Removing one limit exposes the next.** Fast matmuls exposed layernorm. Small weights exposed arithmetic. Predict, then measure, then explain the gap.
5. **Correctness is a tool for speed.** The layer-by-layer check is what made it safe to rewrite kernels aggressively.

## What was surprising

- The textbook tiled matmul lost to a simpler kernel that keeps a 4 x 4 block in registers.
- For decode, using more GPU threads mattered more (6.1x) than laying memory out contiguously (3.4x).
- Layernorm, about the simplest operation in the model, became half of a token's time.
- int8 was predicted to give up to 1.89x and gave 1.42x, because the bottleneck moved.
- A built-in math function (`tanh`) is wrong for large inputs on Apple's GPU backend.
- The demo page slowed down the model it was showing: repainting every frame cost a third of the speed.
- A slow model froze the page that was showing it: without the cache a token is about a second of GPU work in one piece, and the browser could not draw a frame until it finished.
- Conditions move the numbers. Low Power Mode cost the uncached path a third of its speed, and other jobs on the CPU cut the demo page's rate by 40%, so every number records its conditions.

## What it is not

It is GPT-2 small, a 2019 model, and its text drifts into repetition on long runs. Everything was measured on one Mac and one browser. Quality was measured on about 1,100 positions of text written for the test, not a standard benchmark. Speculative decoding only helps when the output repeats earlier text. The demo runs locally and is not hosted anywhere. And the code was written by AI coding agents directed by Amrit Rai, stage by stage, with each stage checked against PyTorch and measured before the next began.

## Questions to test yourself

1. Why does generation get slower as text gets longer without a KV cache, and what exactly is cached?
2. Why is decode memory-bound and prefill compute-bound, using the same weights?
3. What is a roofline, and how was the roof measured?
4. Why did the tiled kernel lose to the blocked one?
5. Why did int8 not give 4x, or even 2x?
6. Why does quantizing the token table hurt quality more than everything else combined?
7. Why is speculative decoding lossless, and when is it useless?
8. How is the engine known to be correct, and why is comparing final text not enough?
9. What is the theoretical maximum decode speed on this GPU at 32-bit, and why is the engine below it?
10. What would come next? (A decode kernel that shares weight reads across rows, and fusing the 159 GPU passes per token.)

## A study path

1. Run `pnpm dev`, open the page in Chrome, and play the tour. Then flip the switches yourself, one at a time, and predict each number before you flip.
2. Read the README's section [Prefill and decode are different problems](README.md#prefill-and-decode-are-different-problems) until you can say it without looking.
3. Run `pnpm compare`, then `pnpm compare --inject eps`, and see the check catch a bug the text hides.
4. Read one kernel pair side by side: the naive matmul and `split`, in [src/engine/kernels](src/engine/kernels). They are short, and the difference between them is the project.
5. Read [docs/stage3.md](docs/stage3.md) and [docs/stage4.md](docs/stage4.md). Those two hold the roofline story from prediction to result.
