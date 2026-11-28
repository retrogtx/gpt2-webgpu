// Starts the Vite dev server and drives the installed Google Chrome against it.
// The Mac's GPU is used through Metal in both headless and headed mode. bench and compare
// print the adapter and refuse a software fallback (assertRealGpu), so a number cannot
// silently come from SwiftShader.
import { join } from "node:path";
import { chromium, type Page } from "playwright-core";
import { createServer } from "vite";
import type { GpuReport } from "../src/gpu/device.ts";

export const root = join(import.meta.dirname, "..");
export const headed = process.argv.includes("--headed");

export interface PageOptions {
  viewport?: { width: number; height: number };
  deviceScaleFactor?: number;
  /** Forces a visible window regardless of --headed. */
  headed?: boolean;
  /** Extra Chrome command-line flags. */
  args?: string[];
  /** Response headers the dev server adds to everything it sends. */
  headers?: Record<string, string>;
}

export function describeGpu(gpu: GpuReport): string {
  const a = gpu.adapter;
  return `${a.vendor} / ${a.architecture}${a.device ? ` / ${a.device}` : ""}${a.description ? ` / ${a.description}` : ""}${a.isFallbackAdapter ? " (SOFTWARE FALLBACK)" : ""}`;
}

export function assertRealGpu(gpu: GpuReport): void {
  const text = describeGpu(gpu).toLowerCase();
  if (gpu.adapter.isFallbackAdapter || text.includes("swiftshader") || text.includes("llvmpipe")) {
    throw new Error(`Chrome gave a software adapter (${describeGpu(gpu)}); rerun with --headed.`);
  }
}

export async function withPage<T>(path: string, run: (page: Page) => Promise<T>, options: PageOptions = {}): Promise<T> {
  const server = await createServer({ root, logLevel: "warn", server: { open: false, headers: options.headers } });
  await server.listen();
  const url = server.resolvedUrls!.local[0];
  const browser = await chromium.launch({ channel: "chrome", headless: !(options.headed ?? headed), args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", ...(options.args ?? [])] });
  try {
    const context = await browser.newContext({ viewport: options.viewport ?? { width: 1280, height: 900 }, deviceScaleFactor: options.deviceScaleFactor ?? 1 });
    const page = await context.newPage();
    page.on("console", (message) => {
      if (message.type() === "error" || process.argv.includes("--verbose")) console.error(`[page ${message.type()}] ${message.text()}`);
    });
    page.on("pageerror", (error) => console.error(`[page error] ${error.message}`));
    console.error(`Chrome ${browser.version()} (${(options.headed ?? headed) ? "headed" : "headless"}) -> ${url}${path}`);
    await page.goto(new URL(path, url).href);
    const result = await run(page);
    await context.close();
    return result;
  } finally {
    await browser.close();
    await server.close();
  }
}

/** Waits for a page to publish its result on `window[key]`, or to report a failure on `window.__error`. */
export async function pageResult<T>(page: Page, key: string, timeoutMs: number): Promise<T> {
  await page.waitForFunction((k) => (window as unknown as Record<string, unknown>)[k] !== undefined || (window as unknown as Record<string, unknown>).__error !== undefined, key, { timeout: timeoutMs });
  const error = await page.evaluate(() => (window as unknown as Record<string, unknown>).__error as string | undefined);
  if (error) throw new Error(`The page failed: ${error}`);
  return page.evaluate((k) => (window as unknown as Record<string, unknown>)[k] as T, key);
}
