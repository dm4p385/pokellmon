// Side-by-side input view screenshots: node scripts/sbs.mjs <base> <outDir> name=#/hash ...
import { chromium } from "playwright";
import fs from "node:fs"; import path from "node:path"; import os from "node:os";
function findChromium() {
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  for (const d of fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse()) {
    const p = path.join(root, d, "chrome-headless-shell-mac-arm64/chrome-headless-shell"); if (fs.existsSync(p)) return p; }
}
const [base, out, ...shots] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ executablePath: findChromium() });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
for (const s of shots) {
  const [name, hash] = s.split("=");
  await page.goto(`${base}/${hash}`); await page.reload();
  await page.getByRole("button", { name: "Side by side" }).click(); await page.waitForTimeout(300);
  await page.locator(".sidebyside").screenshot({ path: path.join(out, `${name}.png`) });
  console.log("shot", name);
}
await browser.close();
