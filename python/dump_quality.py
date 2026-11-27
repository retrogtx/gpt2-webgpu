"""Quality reference: what quantizing the weights costs, measured in PyTorch.

Runs GPT-2 small over a few held-out passages of different kinds at fp32 and with each
quantization of python/quantize.py, and saves to reference/quality/:
  manifest.json          the passages, their token ids, and for every precision the top-1
                         token and the negative log-likelihood of the true next token at
                         every position, with the summary numbers
  <passage>.safetensors  the fp32 logits at every position, for the engine to compare with

The passages were written for this project, so the model has not seen them.

Run from the repo root with: pnpm reference
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

import quantize

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "gpt2"
OUT = ROOT / "reference" / "quality"

PASSAGES = {
    "exposition": (
        "The tide is the slowest clock most people ever watch. Twice a day the sea climbs the harbour wall and twice "
        "a day it falls back, and the whole movement is driven by the moon pulling a little harder on the near side "
        "of the planet than on the far side. The difference is tiny, about one ten-millionth of the weight of the "
        "water, but it acts on an entire ocean at once. In the open sea the bulge it raises is less than a metre "
        "high. It only becomes dramatic where the shape of the coast gets in the way: a long bay that narrows "
        "towards its head squeezes the same volume of water into less and less room, and the level has nowhere to "
        "go but up. That is why two towns a hundred kilometres apart can have tides that differ by ten metres. "
        "Early harbour masters knew none of the physics and still predicted high water to within a few minutes, "
        "because the pattern repeats. They kept tables, compared them with the phase of the moon, and corrected "
        "them every year. The tables came first; the explanation arrived two centuries later and changed almost "
        "nothing about how a ship's captain planned his day."
    ),
    "dialogue": (
        "\"You said the train left at nine,\" Mara said, not looking up from the timetable.\n\n"
        "\"I said it usually leaves at nine.\" Tomas set both bags down on the platform. \"On Sundays it leaves "
        "whenever the driver has finished his coffee.\"\n\n"
        "\"That isn't a timetable. That's a rumour.\"\n\n"
        "\"It's a small station.\" He shrugged. \"Ask the woman at the kiosk if you don't believe me. She has been "
        "selling the same newspapers here for thirty years and she has never once been wrong about the train.\"\n\n"
        "Mara folded the paper along its old creases and put it in her coat pocket. The platform was empty apart "
        "from a dog asleep under the bench and a boy trying to feed a sandwich to a pigeon. Somewhere behind the "
        "hills a bell rang the half hour.\n\n"
        "\"If we miss the connection in the city,\" she said, \"we lose the whole day.\"\n\n"
        "\"Then we lose a day. We have eleven of them.\" He sat down on the larger bag and smiled at her. \"Nobody "
        "ever wrote home to say the holiday was ruined because they spent a morning on a bench in the sun.\"\n\n"
        "She tried to stay annoyed, and found that she couldn't."
    ),
    "code": (
        "def moving_average(values, window):\n"
        "    \"\"\"Return the average of each run of window consecutive values.\"\"\"\n"
        "    if window <= 0:\n"
        "        raise ValueError(\"window must be positive\")\n"
        "    if len(values) < window:\n"
        "        return []\n"
        "    total = sum(values[:window])\n"
        "    result = [total / window]\n"
        "    for i in range(window, len(values)):\n"
        "        # Slide the window: add the new value and drop the oldest one.\n"
        "        total += values[i] - values[i - window]\n"
        "        result.append(total / window)\n"
        "    return result\n\n\n"
        "def test_moving_average():\n"
        "    assert moving_average([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]\n"
        "    assert moving_average([10, 20, 30], 3) == [20.0]\n"
        "    assert moving_average([1, 2], 5) == []\n\n\n"
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.counts = {}\n\n"
        "    def add(self, key):\n"
        "        self.counts[key] = self.counts.get(key, 0) + 1\n\n"
        "    def most_common(self, n):\n"
        "        items = sorted(self.counts.items(), key=lambda item: item[1], reverse=True)\n"
        "        return items[:n]\n"
    ),
    "report": (
        "The city council voted on Tuesday night to close the old river bridge to cars for six months while engineers "
        "replace its deck. The decision, which passed by nine votes to four, follows an inspection in March that "
        "found corrosion in 31 of the bridge's 48 steel beams. Officials said the structure was not in danger of "
        "collapse but could no longer carry heavy vehicles safely.\n\n"
        "About 14,000 vehicles cross the bridge each day. During the closure they will be sent over the northern "
        "bypass, adding an estimated 12 minutes to a typical journey. Buses on routes 4 and 17 will follow the same "
        "detour, and the transport department has promised two extra services an hour at peak times. Pedestrians "
        "and cyclists will be able to use a temporary walkway on the upstream side.\n\n"
        "The work is expected to cost 8.2 million, of which the national government will pay 60 percent. Shop owners "
        "on the east bank, who say they depend on passing traffic, asked the council to keep one lane open. The "
        "chief engineer replied that doing so would double the length of the project. Work begins on the first "
        "Monday of September."
    ),
}


def run(model, ids):
    """Logits at every position, as float64."""
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0].double().numpy()


def measure(logits, ids):
    """Top-1 token at every position and the negative log-likelihood of each true next token."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    nll = -log_probs[np.arange(len(ids) - 1), ids[1:]]
    return logits.argmax(axis=-1), nll


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    tok = GPT2TokenizerFast.from_pretrained(WEIGHTS, local_files_only=True)
    base = GPT2LMHeadModel.from_pretrained(WEIGHTS, local_files_only=True).to("cpu", torch.float32).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    passages = [{"name": name, "text": text, "token_ids": tok(text)["input_ids"]} for name, text in PASSAGES.items()]
    positions = sum(len(p["token_ids"]) - 1 for p in passages)

    reference = {}
    results = {}
    for precision in ("fp32",) + quantize.PRECISIONS:
        model = copy.deepcopy(base)
        if precision != "fp32":
            quantize.apply(model, copy.deepcopy(model).double(), precision)
        top1, nll, max_err, sum_err, count = [], [], 0.0, 0.0, 0
        for p in passages:
            logits = run(model, p["token_ids"])
            if precision == "fp32":
                reference[p["name"]] = logits
                save_file({"logits": logits.astype(np.float32)}, OUT / f"{p['name']}.safetensors")
            best, losses = measure(logits, np.array(p["token_ids"]))
            top1.append(best.tolist())
            nll.append(losses.tolist())
            err = np.abs(logits - reference[p["name"]])
            max_err, sum_err, count = max(max_err, float(err.max())), sum_err + float(err.sum()), count + err.size
        base_top1 = results["fp32"]["top1"] if results else top1
        # Agreement is counted where a next token is predicted and can be scored: every position but each passage's last.
        agree = sum(int(a == b) for mine, theirs in zip(top1, base_top1) for a, b in zip(mine[:-1], theirs[:-1]))
        results[precision] = {
            "perplexity": float(np.exp(np.concatenate([np.array(x) for x in nll]).mean())),
            "top1_agreement_with_fp32": agree / positions,
            "max_logit_err_vs_fp32": max_err,
            "mean_logit_err_vs_fp32": sum_err / count,
            "top1": top1,
            "nll": nll,
        }
        r = results[precision]
        print(f"{precision:12s} perplexity {r['perplexity']:.4f}  top-1 agreement with fp32 {agree}/{positions} ({100 * agree / positions:.2f}%)  logit error max {max_err:.4f} mean {sum_err / count:.5f}")

    (OUT / "manifest.json").write_text(json.dumps({"torch": torch.__version__, "positions": positions, "passages": passages, "pytorch": results}))
    print(f"{len(passages)} passages, {sum(len(p['token_ids']) for p in passages)} tokens, {positions} predicted positions; wrote {OUT}/")


if __name__ == "__main__":
    main()
