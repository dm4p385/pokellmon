// Screenshot of the "replaying from seed" loading state: the timeline request is held for a few seconds.
import { chromium } from "playwright";
import fs from "node:fs"; import path from "node:path"; import os from "node:os";
function findChromium() {
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  for (const d of fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse()) {
    const p = path.join(root, d, "chrome-headless-shell-mac-arm64/chrome-headless-shell"); if (fs.existsSync(p)) return p; }
}
const [base, out, route] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: findChromium() });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 700 } })).newPage();
await page.route("**/api/timeline/**", async (r) => { await new Promise((s) => setTimeout(s, 4000)); await r.continue(); });
await page.goto(`${base}/#${route}`);
await page.reload();
await page.waitForTimeout(2500);
await page.screenshot({ path: out });
console.log("text:", (await page.locator(".stateview").innerText()).replace(/\s+/g, " "));
await browser.close();
