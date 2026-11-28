"""PyTorch's side of docs/comparison.md, and the workload every engine there runs.

  uv run versus_torch.py --workload
      writes docs/comparison/workload.json: the two prompts as token ids, and PyTorch's
      greedy continuation of each (fp32, CPU), which every other engine is checked against
  uv run versus_torch.py --device mps --dtype fp16 --runs 2
      one configuration: an untimed generation of each prompt, then --runs timed ones;
      prints one line of JSON

A generation here is a loop over the model with its KV cache, not model.generate(): the
prompt in one pass, then one token per pass. Each pass ends when the next token's id is a
Python int, and reading it waits for the device, so the clock only counts finished work.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "gpt2"
WORKLOAD = ROOT / "docs" / "comparison" / "workload.json"
SHORT = "Hello, I'm a language model,"


def generate(model, prompt: list[int], new_tokens: int, device: str):
    """Greedy. Returns the new ids, each one's arrival in ms since the start, and the smallest gap between the top two logits."""
    ids, at, margin = [], [], float("inf")
    tokens = torch.tensor([prompt], device=device)
    past = None
    if device == "mps":
        torch.mps.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(new_tokens):
            out = model(input_ids=tokens, cache=past, use_cache=True)
            past = out.cache
            top = out.logits[0, -1].float().topk(2)
            ids.append(int(top.indices[0]))
            at.append((time.perf_counter() - start) * 1000)
            margin = min(margin, float(top.values[0] - top.values[1]))
            tokens = top.indices[:1].view(1, 1)
    return ids, at, margin


def write_workload():
    import dump_quality

    tokenizer = GPT2TokenizerFast.from_pretrained(WEIGHTS)
    passages = dict(dump_quality.PASSAGES)
    long_text = "\n\n".join(passages[name] for name in ["exposition", "dialogue", "report", "code"])
    prompts = [
        {"name": "short", "about": "the benchmark sentence", "ids": tokenizer(SHORT).input_ids, "newTokens": 128},
        {"name": "long", "about": "the four passages of python/dump_quality.py joined, first 1,000 tokens", "ids": tokenizer(long_text).input_ids[:1000], "newTokens": 16},
    ]
    model = GPT2LMHeadModel.from_pretrained(WEIGHTS).eval()
    for prompt in prompts:
        prompt["expected"], _, margin = generate(model, prompt["ids"], prompt["newTokens"], "cpu")
        prompt["smallestMargin"] = round(margin, 4)
        prompt["text"] = tokenizer.decode(prompt["ids"])
        prompt["expectedText"] = tokenizer.decode(prompt["expected"])
        print(f"{prompt['name']}: {len(prompt['ids'])} prompt tokens, {prompt['newTokens']} new, smallest top-1 margin {margin:.3f}: {prompt['expectedText'][:90]!r}")
    WORKLOAD.parent.mkdir(parents=True, exist_ok=True)
    WORKLOAD.write_text(json.dumps({"model": "openai-community/gpt2", "decoding": "greedy", "expectedFrom": f"PyTorch {torch.__version__}, transformers {transformers.__version__}, fp32, CPU, KV cache", "prompts": prompts}, indent=1) + "\n")
    print(f"Wrote {WORKLOAD}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 keeps PyTorch's default")
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.workload:
        return write_workload()

    if args.threads:
        torch.set_num_threads(args.threads)
    prompts = json.loads(WORKLOAD.read_text())["prompts"]
    loading = time.perf_counter()
    model = GPT2LMHeadModel.from_pretrained(WEIGHTS, dtype=torch.float16 if args.dtype == "fp16" else torch.float32).eval().to(args.device)
    load_ms = (time.perf_counter() - loading) * 1000
    for prompt in prompts:
        generate(model, prompt["ids"], prompt["newTokens"], args.device)
    runs = []
    for _ in range(args.runs):
        for prompt in prompts:
            ids, at, _ = generate(model, prompt["ids"], prompt["newTokens"], args.device)
            runs.append({"prompt": prompt["name"], "ids": ids, "tokenMs": [round(ms, 3) for ms in at]})
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version()}
    json.dump({"versions": versions, "threads": torch.get_num_threads() if args.device == "cpu" else None, "loadMs": round(load_ms), "runs": runs}, sys.stdout)
    print()


if __name__ == "__main__":
    main()
