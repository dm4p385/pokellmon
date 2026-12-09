// Takes screenshots of every screen from a running dev server (fixture mode).
//   VITE_FIXTURES=1 npm run dev &   then   node scripts/shots.mjs [baseUrl]
// Uses a Chromium already in the Playwright cache (PLAYWRIGHT_CHROMIUM env overrides the path).
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const base = process.argv[2] || "http://127.0.0.1:5180";
const out = path.resolve(process.cwd(), "../../scratch/explorer-shots");
fs.mkdirSync(out, { recursive: true });

function findChromium() {
  if (process.env.PLAYWRIGHT_CHROMIUM) return process.env.PLAYWRIGHT_CHROMIUM;
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  const dirs = fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse();
  for (const d of dirs) {
    const p = path.join(root, d, "chrome-headless-shell-mac-arm64/chrome-headless-shell");
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const routes = JSON.parse(fs.readFileSync(new URL("./routes.json", import.meta.url)));
const only = process.argv[3];
const browser = await chromium.launch({ executablePath: findChromium() });
for (const theme of ["light", "dark"]) {
  for (const width of [1440, 1024]) {
    if (theme === "dark" && width === 1024) continue;
    const ctx = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme });
    const page = await ctx.newPage();
    page.on("pageerror", (e) => console.log("PAGEERROR", e.message));
    page.on("response", (r) => r.status() >= 400 && console.log("HTTP", r.status(), r.url()));
    page.on("console", (m) => m.type() === "error" && !m.text().includes("Failed to load resource") && console.log("CONSOLE", m.text()));
    for (const r of routes) {
      if (only && !r.name.includes(only)) continue;
      await page.goto(`${base}/#${r.hash}`);
      await page.waitForTimeout(r.wait ?? 700);
      const file = path.join(out, `${r.name}-${theme}-${width}.png`);
      await page.screenshot({ path: file, fullPage: r.full !== false });
      console.log("shot", file);
    }
    await ctx.close();
  }
}
await browser.close();
