// Screenshots + error report of routes against a running server (real data).
//   node scripts/real.mjs <baseUrl> <outDir> <name=#/hash>... [--themes=light,dark] [--widths=1440,1024] [--wait=ms] [--viewport]
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const args = process.argv.slice(2);
const base = args.shift();
const out = path.resolve(args.shift());
const opt = Object.fromEntries(args.filter((a) => a.startsWith("--")).map((a) => a.slice(2).split("=")));
const routes = args.filter((a) => !a.startsWith("--")).map((a) => { const i = a.indexOf("="); return [a.slice(0, i), a.slice(i + 1)]; });
const themes = (opt.themes || "light").split(",");
const widths = (opt.widths || "1440").split(",").map(Number);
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
const browser = await chromium.launch({ executablePath: findChromium() });
for (const theme of themes) for (const width of widths) {
  const ctx = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme });
  const page = await ctx.newPage();
  const errs = [];
  page.on("pageerror", (e) => errs.push("PAGEERROR " + e.message));
  page.on("response", (r) => r.status() >= 400 && errs.push(`HTTP ${r.status()} ${r.url()}`));
  page.on("console", (m) => m.type() === "error" && !m.text().includes("Failed to load resource") && errs.push("CONSOLE " + m.text()));
  for (const [name, hash] of routes) {
    errs.length = 0;
    const t0 = Date.now();
    await page.goto(`${base}/${hash.startsWith("#") ? hash : "#" + hash}`);
    await page.reload();
    try { await page.waitForFunction(() => !document.querySelector(".spinner"), null, { timeout: 120000 }); } catch { errs.push("STILL LOADING"); }
    await page.waitForTimeout(Number(opt.wait || 500));
    const errText = await page.evaluate(() => [...document.querySelectorAll(".stateview.err, .banner-bad")].map((e) => e.textContent.slice(0, 200)).join(" | "));
    const file = path.join(out, `${name}-${theme}-${width}.png`);
    await page.screenshot({ path: file, fullPage: !opt.viewport });
    console.log(`${name} ${theme} ${width} ${Date.now() - t0}ms${errText ? "  UI-ERR: " + errText : ""}${errs.length ? "  ERRS: " + errs.join("; ") : ""}`);
  }
  await ctx.close();
}
await browser.close();
