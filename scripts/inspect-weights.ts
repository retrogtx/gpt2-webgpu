// Prints every tensor in the downloaded checkpoint using the project's own safetensors parser.
import { closeSync, openSync, readSync, statSync } from "node:fs";
import { join } from "node:path";
import { headerLength, parseHeader } from "../src/safetensors.ts";

const path = process.argv[2] ?? join(import.meta.dirname, "..", "weights", "gpt2", "model.safetensors");
const fd = openSync(path, "r");
const prefix = new Uint8Array(8);
readSync(fd, prefix, 0, 8, 0);
const bytes = new Uint8Array(8 + headerLength(prefix));
readSync(fd, bytes, 0, bytes.byteLength, 0);
closeSync(fd);

const header = parseHeader(bytes, statSync(path).size);
console.log(`${path}\nheader ${bytes.byteLength - 8} bytes, data starts at ${header.dataStart}, metadata ${JSON.stringify(header.metadata)}`);
let elements = 0;
for (const t of header.tensors.values()) {
  elements += t.shape.reduce((a, b) => a * b, 1);
  console.log(`${t.name.padEnd(28)} ${t.dtype.padEnd(4)} ${JSON.stringify(t.shape).padEnd(18)} @${t.byteOffset}`);
}
console.log(`${header.tensors.size} tensors, ${elements} elements`);
