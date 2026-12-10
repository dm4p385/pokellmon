import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import fs from "node:fs";
import path from "node:path";

// DEV ONLY: serves fixtures/ at /__fixtures__/ so the app can run without the Python backend.
function fixtures(): Plugin {
  const root = path.resolve(__dirname, "fixtures");
  return {
    name: "explorer-fixtures",
    configureServer(server) {
      server.middlewares.use("/__fixtures__", (req, res) => {
        const rel = decodeURIComponent((req.url || "/").split("?")[0]);
        const file = path.resolve(root, "." + rel);
        if (!file.startsWith(root) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
          res.statusCode = 404;
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ error: `fixture not found: ${rel}` }));
          return;
        }
        res.setHeader("Content-Type", "application/json");
        res.end(fs.readFileSync(file));
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), fixtures()],
  server: {
    port: 5180,
    strictPort: true,
    proxy: { "/api": process.env.EXPLORER_API || "http://127.0.0.1:8771" },
  },
  base: "./",
  build: { outDir: "dist", sourcemap: false },
});
