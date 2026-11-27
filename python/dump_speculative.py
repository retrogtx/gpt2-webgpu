"""Greedy references for the speculative-decoding check.

Speculative decoding must not change the output. This saves PyTorch's greedy continuation
of prompts on which an n-gram drafter both hits and misses: the continuation copies some
spans of the prompt and departs from others. The engine, with drafting on and off, has to
produce these tokens.

Writes reference/speculative.json. Run from the repo root with: pnpm reference
"""

import json
from pathlib import Path

import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from dump_reference import greedy

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "gpt2"
OUT = ROOT / "reference" / "speculative.json"

NEW_TOKENS = 96

PROMPTS = {
    # A list whose entries share a frame and differ in their contents.
    "forecast": (
        "Weather for the week.\n"
        "Monday: rain in the morning, high of 12 degrees, wind from the west.\n"
        "Tuesday: rain in the morning, high of 14 degrees, wind from the north.\n"
        "Wednesday: sun in the afternoon, high of 18 degrees, wind from the west.\n"
        "Thursday:"
    ),
    # Code with a repeated shape.
    "code": (
        "def get_name(self):\n    return self.name\n\n"
        "def set_name(self, value):\n    self.name = value\n\n"
        "def get_email(self):\n    return self.email\n\n"
        "def set_email(self, value):\n    self.email = value\n\n"
        "def get_phone(self):\n"
    ),
}


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    tok = GPT2TokenizerFast.from_pretrained(WEIGHTS, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(WEIGHTS, local_files_only=True).to("cpu", torch.float32).eval()
    prompts = []
    for name, text in PROMPTS.items():
        ids = tok(text)["input_ids"]
        new, margins = greedy(model, ids, NEW_TOKENS)
        prompts.append({"name": name, "text": text, "token_ids": ids, "new_token_ids": new, "top1_minus_top2": margins, "new_text": tok.decode(new)})
        print(f"{name}: {len(ids)} prompt tokens, smallest top1-top2 gap {min(margins):.4f}\n  {tok.decode(new)!r}")
    OUT.write_text(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu", "dtype": "float32", "prompts": prompts}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
