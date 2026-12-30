// Take the scanner screenshots for docs/img. Run after `npm run build`:
//   node e2e/screenshots.mjs ../docs/img
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";

const out = resolve(process.argv[2] ?? "../docs/img");
const siteDir = resolve(import.meta.dirname, "..");
const port = 4183;
const origin = `http://127.0.0.1:${port}`;
const work = mkdtempSync(join(tmpdir(), "holup-shots-"));
const fx = spawnSync("uv", ["run", "python", join(siteDir, "e2e", "make_fixtures.py"), work], {
  cwd: resolve(siteDir, ".."),
});
if (fx.status !== 0) throw new Error(`fixtures failed: ${fx.stderr}`);

const preview = spawn("npx", ["vite", "preview", "--port", String(port), "--strictPort", "--host", "127.0.0.1"], {
  cwd: siteDir,
  stdio: "ignore",
});
for (let i = 0; i < 50; i++) {
  try {
    if ((await fetch(origin)).ok) break;
  } catch {
    await new Promise((r) => setTimeout(r, 200));
  }
}

const browser = await chromium.launch();
const sizes = { desktop: { width: 1440, height: 900 }, mobile: { width: 390, height: 844 } };
for (const [name, viewport] of Object.entries(sizes)) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: 1, reducedMotion: "reduce" });
  const page = await context.newPage();
  // Hold the runtime download so the loading state can be captured.
  await page.route("https://cdn.jsdelivr.net/**", async (route) => {
    await new Promise((r) => setTimeout(r, 2500));
    await route.continue();
  });
  const shot = (what, tall) =>
    page.screenshot({
      path: join(out, `scanner-${name}-${what}.png`),
      ...(tall ? { fullPage: true, clip: { x: 0, y: 0, width: viewport.width, height: 1500 } } : {}),
    });
  await page.goto(origin);
  await page.waitForSelector(".paper");
  await shot("idle");
  await page.setInputFiles('input[type="file"]', join(work, "clean.gguf"));
  await page.waitForSelector(".busy");
  await shot("scanning");
  await page.waitForSelector('.paper[aria-label*="clean.gguf"]', { timeout: 60000 });
  await shot("clean", name === "mobile");
  await page.setInputFiles('input[type="file"]', join(work, "injected.gguf"));
  await page.waitForSelector('.paper[aria-label*="injected.gguf"]');
  await shot("findings", name === "mobile");
  await context.close();
}
await browser.close();
preview.kill();
