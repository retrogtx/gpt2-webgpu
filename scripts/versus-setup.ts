// Fetches what the other engines of docs/comparison.md need into engines/ (gitignored, about
// 2.4 GB): llama.cpp's release build for Apple silicon and its converter, GGUF files converted
// from weights/gpt2, transformers.js with the ONNX Runtime Web files it loads, and the ONNX
// builds of GPT-2 it runs. Every version is pinned here. Steps already done are skipped.
//   pnpm versus:setup
// Needs pnpm fetch-weights first, and uv, curl, and tar. PyTorch and MLX come with uv.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { root } from "./chrome.ts";

const LLAMA_BUILD = "b12818";
const TRANSFORMERS_JS = "4.3.2";
const ONNX_RUNTIME_WEB = "1.31.0-dev.20260914-8d85527a0";
const ONNX_MODEL = "onnx-community/gpt2-ONNX";
const ONNX_MODEL_REVISION = "1975fb9b4a2a92bd99f457407337ee25ab6cfde0";

const run = (command: string, args: string[], cwd = root) => execFileSync(command, args, { cwd, stdio: ["ignore", "inherit", "inherit"] });
function fetchTo(url: string, file: string) {
  if (existsSync(file)) return;
  console.log("Fetching " + url);
  run("curl", ["-fL", "--no-progress-meter", "-o", file + ".part", url]);
  run("mv", [file + ".part", file]);
}
function unpack(url: string, into: string, members: string[] = []) {
  if (existsSync(into)) return;
  const archive = into + ".tar.gz";
  fetchTo(url, archive);
  mkdirSync(into, { recursive: true });
  run("tar", ["xzf", archive, "-C", into, "--strip-components", "1", ...members.flatMap((member) => ["--include", "*/" + member])]);
  run("rm", [archive]);
}

const llama = join(root, "engines", "llama.cpp");
mkdirSync(llama, { recursive: true });
unpack("https://github.com/ggml-org/llama.cpp/releases/download/" + LLAMA_BUILD + "/llama-" + LLAMA_BUILD + "-bin-macos-arm64.tar.gz", join(llama, "bin"));
unpack("https://github.com/ggml-org/llama.cpp/archive/refs/tags/" + LLAMA_BUILD + ".tar.gz", join(llama, "src"), ["convert_hf_to_gguf.py", "conversion/*", "gguf-py/*", "LICENSE"]);
if (!existsSync(join(llama, "gpt2-q8_0.gguf"))) run("uv", ["run", "-q", "--with", "sentencepiece", "--with", "protobuf", "--with", "pyyaml", "--with", "tqdm", "--with", "requests", "versus_gguf.py"], join(root, "python"));

const tjs = join(root, "engines", "transformers.js");
mkdirSync(join(tjs, "ort"), { recursive: true });
unpack("https://registry.npmjs.org/@huggingface/transformers/-/transformers-" + TRANSFORMERS_JS + ".tgz", join(tjs, "package"));
for (const file of ["ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"]) fetchTo("https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ONNX_RUNTIME_WEB + "/dist/" + file, join(tjs, "ort", file));
const model = join(tjs, "models", ONNX_MODEL);
mkdirSync(join(model, "onnx"), { recursive: true });
for (const file of ["config.json", "generation_config.json", "onnx/model.onnx", "onnx/model_fp16.onnx", "onnx/model_quantized.onnx"]) fetchTo("https://huggingface.co/" + ONNX_MODEL + "/resolve/" + ONNX_MODEL_REVISION + "/" + file, join(model, file));

console.log("engines/ is ready. llama.cpp " + LLAMA_BUILD + ", transformers.js " + TRANSFORMERS_JS + ", onnxruntime-web " + ONNX_RUNTIME_WEB + ", " + ONNX_MODEL + " at " + ONNX_MODEL_REVISION.slice(0, 7) + ".");
