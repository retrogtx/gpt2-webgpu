"""Converts weights/gpt2 to GGUF for llama.cpp at F32, F16, and Q8_0, for docs/comparison.md.

  uv run --with sentencepiece --with protobuf --with pyyaml --with tqdm --with requests versus_gguf.py

pnpm versus:setup runs this after putting llama.cpp's converter under engines/llama.cpp/src.
The checkpoint stores each layer's causal mask as a tensor (h.N.attn.bias). It is not a
weight, and this build of the converter stops on it, so the copy handed to the converter
leaves those twelve tensors out. Every weight is passed through unchanged.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
LLAMA = ROOT / "engines" / "llama.cpp"
source, copy = ROOT / "weights" / "gpt2", LLAMA / "hf-gpt2"

copy.mkdir(parents=True, exist_ok=True)
for file in source.iterdir():
    if file.name != "model.safetensors":
        shutil.copy(file, copy / file.name)
tensors = load_file(source / "model.safetensors")
weights = {name: tensor for name, tensor in tensors.items() if not name.endswith((".attn.bias", ".attn.masked_bias"))}
save_file(weights, copy / "model.safetensors", metadata={"format": "pt"})
print(f"{len(tensors)} tensors in the checkpoint, {len(weights)} weights kept")

for kind in ["f32", "f16", "q8_0"]:
    target = LLAMA / f"gpt2-{kind}.gguf"
    subprocess.run([sys.executable, str(LLAMA / "src" / "convert_hf_to_gguf.py"), str(copy), "--outfile", str(target), "--outtype", kind], check=True, capture_output=True)
    print(f"{target.name}: {target.stat().st_size / 1e6:.0f} MB")
