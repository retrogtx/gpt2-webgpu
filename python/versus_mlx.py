"""MLX's side of docs/comparison.md: GPT-2 small through mlx-lm on the Mac's GPU.

  uv run --with mlx-lm==0.32.2 versus_mlx.py --dtype fp16 --runs 2

The first run at a precision converts weights/gpt2 into engines/mlx/. A generation is the
same loop as in versus_torch.py: the prompt in one pass, then one token per pass through the
KV cache, each pass ending when the next token's id is a Python int.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parent.parent


def generate(model, prompt: list[int], new_tokens: int):
    ids, at = [], []
    tokens = mx.array([prompt])
    cache = make_prompt_cache(model)
    start = time.perf_counter()
    for _ in range(new_tokens):
        token = mx.argmax(model(tokens, cache=cache)[0, -1])
        ids.append(token.item())
        at.append((time.perf_counter() - start) * 1000)
        tokens = token.reshape(1, 1)
    return ids, at


parser = argparse.ArgumentParser()
parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
parser.add_argument("--runs", type=int, default=2)
args = parser.parse_args()

path = ROOT / "engines" / "mlx" / ("gpt2-" + args.dtype)
if not path.exists():
    mlx_lm.convert(str(ROOT / "weights" / "gpt2"), str(path), dtype="float16" if args.dtype == "fp16" else "float32")
prompts = json.loads((ROOT / "docs" / "comparison" / "workload.json").read_text())["prompts"]
loading = time.perf_counter()
model, _ = mlx_lm.load(str(path))
mx.eval(model.parameters())
load_ms = (time.perf_counter() - loading) * 1000
for prompt in prompts:
    generate(model, prompt["ids"], prompt["newTokens"])
runs = []
for _ in range(args.runs):
    for prompt in prompts:
        ids, at = generate(model, prompt["ids"], prompt["newTokens"])
        runs.append({"prompt": prompt["name"], "ids": ids, "tokenMs": [round(ms, 3) for ms in at]})
versions = {"mlx": mx.__version__, "mlx-lm": mlx_lm.__version__, "python": platform.python_version()}
json.dump({"versions": versions, "threads": None, "loadMs": round(load_ms), "runs": runs}, sys.stdout)
print()
