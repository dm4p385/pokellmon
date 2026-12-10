// Clicks every openable breakdown cell of a source page and checks the case table count against the cell's n.
//   node scripts/click.mjs <baseUrl> <sid>...
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
function findChromium() {
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  const dirs = fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse();
  for (const d of dirs) { const p = path.join(root, d, "chrome-headless-shell-mac-arm64/chrome-headless-shell"); if (fs.existsSync(p)) return p; }
}
const [base, ...sids] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: findChromium() });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
const errs = [];
page.on("pageerror", (e) => errs.push(e.message));
for (const sid of sids) {
  await page.goto(`${base}/#/s/${sid}`);
  await page.reload();
  await page.waitForSelector(".bk-open");
  const n = await page.locator(".bk-open").count();
  let bad = 0;
  for (let i = 0; i < n; i++) {
    const btn = page.locator(".bk-open").nth(i);
    const text = (await btn.innerText()).replace(/\s+/g, " ");
    const nn = /n=(\d+)/.exec(text)?.[1];
    const pctv = /(\d+)%/.exec(text)?.[1];
    const title = await btn.getAttribute("title");
    await btn.click();
    await page.waitForTimeout(80);
    const count = (await page.locator(".filters .count").innerText()).replace(/,/g, "");
    const shown = /^(\d+) of/.exec(count)?.[1];
    // the table counts cases in the row; for stop cause / quest step the cell n is all cases, so compare against the share
    const raw = /^\s*(\d+)\s+n=/.exec(text)?.[1];
    const ok = shown === nn || (raw != null && shown === raw) || (pctv != null && nn != null && Math.abs(Number(shown) / Number(nn) - Number(pctv) / 100) < 0.006);
    if (!ok) { bad++; console.log("MISMATCH", sid, title, "| cell:", text, "| table shows", shown); }
  }
  console.log(sid, "cells", n, "mismatches", bad);
}
console.log("page errors", errs);
await browser.close();
