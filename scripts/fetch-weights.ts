// Downloads GPT-2 small from Hugging Face into weights/gpt2 (gitignored).
// The Python reference loads the same folder, so the model exists on disk once.
import { createHash } from "node:crypto";
import { createWriteStream, existsSync, mkdirSync, renameSync, statSync } from "node:fs";
import { join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const REPO = "openai-community/gpt2";
const FILES = ["config.json", "generation_config.json", "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "model.safetensors"];
const dir = join(import.meta.dirname, "..", "weights", "gpt2");
mkdirSync(dir, { recursive: true });

for (const name of FILES) {
  const url = `https://huggingface.co/${REPO}/resolve/main/${name}`;
  const dest = join(dir, name);
  // For files stored in git LFS, Hugging Face reports the content's sha256 in x-linked-etag.
  const head = await fetch(url, { method: "HEAD", redirect: "manual" });
  const size = Number(head.headers.get("x-linked-size") ?? head.headers.get("content-length") ?? NaN);
  const etag = (head.headers.get("x-linked-etag") ?? "").replaceAll('"', "");
  const sha256 = /^[0-9a-f]{64}$/.test(etag) ? etag : undefined;

  if (existsSync(dest) && (Number.isNaN(size) || statSync(dest).size === size)) {
    console.log(`have  ${name} (${statSync(dest).size} bytes)`);
    continue;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const hash = createHash("sha256");
  let received = 0;
  let lastLogged = 0;
  const part = `${dest}.part`;
  await pipeline(
    Readable.fromWeb(res.body as import("node:stream/web").ReadableStream<Uint8Array>),
    async function* (source) {
      for await (const chunk of source) {
        hash.update(chunk);
        received += chunk.length;
        if (received - lastLogged > 64 * 1024 * 1024) {
          lastLogged = received;
          console.log(`  ${name}: ${(received / 1e6).toFixed(0)} MB`);
        }
        yield chunk;
      }
    },
    createWriteStream(part),
  );
  const digest = hash.digest("hex");
  if (sha256 && digest !== sha256) throw new Error(`${name}: sha256 ${digest} does not match Hugging Face's ${sha256}`);
  renameSync(part, dest);
  console.log(`saved ${name} (${received} bytes${sha256 ? ", sha256 verified" : ""})`);
}
