import { createReadStream, statSync } from "node:fs";
import { join, normalize } from "node:path";
import { defineConfig, type Connect, type Plugin } from "vite";

const root = import.meta.dirname;

// Weights and reference dumps are large and gitignored, so they are served straight
// from their folders instead of being copied through public/ into every build.
function serveLocalData(): Plugin {
  const handler: Connect.NextHandleFunction = (req, res, next) => {
    const url = (req.url ?? "").split("?")[0];
    if (!url.startsWith("/weights/") && !url.startsWith("/reference/")) return next();
    const path = normalize(join(root, decodeURIComponent(url)));
    if (!path.startsWith(root)) return next();
    let size: number;
    try {
      size = statSync(path).size;
    } catch {
      res.statusCode = 404;
      res.end(`${url} not found. Run pnpm fetch-weights and pnpm reference.`);
      return;
    }
    res.setHeader("Content-Length", size);
    res.setHeader("Content-Type", url.endsWith(".json") ? "application/json" : "application/octet-stream");
    res.setHeader("Cache-Control", "no-cache");
    createReadStream(path).pipe(res);
  };
  return {
    name: "serve-local-data",
    configureServer: (server) => void server.middlewares.use(handler),
    configurePreviewServer: (server) => void server.middlewares.use(handler),
  };
}

export default defineConfig({
  plugins: [serveLocalData()],
  build: {
    target: "es2023",
    rollupOptions: {
      input: {
        main: join(root, "index.html"),
        compare: join(root, "compare.html"),
        bench: join(root, "bench.html"),
        versus: join(root, "versus.html"),
      },
    },
  },
  server: { port: 5173, strictPort: false },
});
