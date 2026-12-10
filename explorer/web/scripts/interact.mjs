// Interaction checks on real data: zoom, keyboard stepping, quest tick jump, featured link.
import { chromium } from "playwright";
import fs from "node:fs"; import path from "node:path"; import os from "node:os";
function findChromium() {
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  for (const d of fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse()) {
    const p = path.join(root, d, "chrome-headless-shell-mac-arm64/chrome-headless-shell"); if (fs.existsSync(p)) return p; }
}
const [base, out] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ executablePath: findChromium() });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
const errs = []; page.on("pageerror", (e) => errs.push(e.message)); page.on("response", (r) => r.status() >= 400 && errs.push(r.status() + " " + r.url()));
const check = (name, ok, extra = "") => console.log(ok ? "PASS" : "FAIL", name, extra);
await page.goto(`${base}/#/s/e3/c/900000/a/qwen/step/60`); await page.reload();
await page.waitForSelector(".mapwrap svg");
const hash0 = await page.evaluate(() => location.hash);
await page.keyboard.press("ArrowRight"); await page.waitForTimeout(200);
check("ArrowRight advances the step", (await page.evaluate(() => location.hash)).endsWith("/step/61"), await page.evaluate(() => location.hash));
const vb0 = await page.locator(".mapwrap svg").getAttribute("viewBox");
await page.getByText("Follow the player").click(); await page.waitForTimeout(150);
const vb1 = await page.locator(".mapwrap svg").getAttribute("viewBox");
check("Follow the player zooms in", vb0 !== vb1, `${vb0} -> ${vb1}`);
await page.locator(".mapwrap").screenshot({ path: path.join(out, "map-zoomed.png") });
await page.getByRole("button", { name: "Whole map" }).click(); await page.waitForTimeout(150);
check("Whole map restores", (await page.locator(".mapwrap svg").getAttribute("viewBox")) === vb0);
await page.locator(".questbar .btn").first().click(); await page.waitForTimeout(200);
const h = await page.evaluate(() => location.hash);
check("quest tick jumps to the completing step", /step\/(58|94)$/.test(h), h);
const tick = await page.locator(".questbar li.done").count();
check("quest step 1 is ticked at its completing step", tick >= 1, `${tick} ticked`);
await page.goto(`${base}/#/s/e3/c/900000/a/qwen/step/2`); await page.reload(); await page.waitForSelector(".questbar");
check("no quest ticks before any step completes", (await page.locator(".questbar li.done").count()) === 0);
await page.goto(`${base}/#/`); await page.reload(); await page.waitForSelector(".btn.primary");
await page.locator(".btn.primary").click(); await page.waitForSelector(".mapwrap svg, .stateview.err, .battle", { timeout: 60000 });
console.log("featured opens:", await page.evaluate(() => location.hash));
console.log("errors:", errs);
await browser.close();
