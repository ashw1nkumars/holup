// Local end-to-end check of the in-browser scanner. Not part of CI: it needs a built site, uv,
// the cached Playwright chromium, and optionally a real model and network access.
//
//   cd site && npm run build && node e2e/scan.mjs [--model PATH] [--url HF_RESOLVE_URL] [--shots DIR]
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, existsSync, mkdirSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { chromium } from "playwright-core";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const siteDir = resolve(import.meta.dirname, "..");
const repo = resolve(siteDir, "..");
const model = opt("--model", join(homedir(), "models", "Qwen3.5-9B-Q6_K.gguf"));
const hfUrl = opt("--url", "");
const shots = opt("--shots", "");
const port = 4179;
const origin = `http://127.0.0.1:${port}`;

const work = mkdtempSync(join(tmpdir(), "holup-e2e-"));
const fx = spawnSync("uv", ["run", "python", join(siteDir, "e2e", "make_fixtures.py"), work], { cwd: repo });
if (fx.status !== 0) throw new Error(`fixtures failed: ${fx.stderr}`);

function cli(target, cwd) {
  const r = spawnSync("uv", ["run", "--project", repo, "holup", "scan", target, "--format", "json"], {
    cwd,
    maxBuffer: 1 << 26,
  });
  return JSON.parse(r.stdout.toString());
}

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
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
const page = await context.newPage();
const problems = [];
const hosts = new Map();
page.on("console", (m) => {
  if (m.type() === "error") problems.push(`console: ${m.text()}`);
});
page.on("pageerror", (e) => problems.push(`pageerror: ${e.message}`));
context.on("request", (r) => {
  const u = new URL(r.url());
  if (u.protocol.startsWith("http")) hosts.set(u.host, (hosts.get(u.host) ?? 0) + 1);
  if (r.method() !== "GET") problems.push(`non-GET request: ${r.method()} ${u.host}`);
});

await page.goto(origin);
await page.waitForSelector(".paper");
if (shots) {
  mkdirSync(shots, { recursive: true });
  await page.screenshot({ path: join(shots, "scanner-desktop-idle.png") });
}

let failed = false;
const results = [];

async function scanVia(label, act, expectName, target, cwd, shotName) {
  const t0 = Date.now();
  await act();
  await page.waitForSelector(`.paper[aria-label*="${expectName}"]`, { timeout: 180000 });
  const ms = Date.now() - t0;
  const status = (await page.locator(".scan-status").innerText()).replace(/\s+/g, " ");
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByText("download report (JSON)").click()]);
  const mine = JSON.parse(readFileSync(await download.path(), "utf8"));
  const theirs = cli(target, cwd);
  const same = JSON.stringify(mine) === JSON.stringify(theirs);
  if (!same) failed = true;
  results.push({ label, ms, status, parity: same, findings: mine.files[0].findings.length });
  if (shots && shotName) await page.screenshot({ path: join(shots, shotName) });
  return mine;
}

const pick = (path) => () => page.setInputFiles('input[type="file"]', path);

await scanVia("clean (first scan, includes runtime load)", pick(join(work, "clean.gguf")), "clean.gguf", "clean.gguf", work, "scanner-desktop-clean.png");
await scanVia("injected template", pick(join(work, "injected.gguf")), "injected.gguf", "injected.gguf", work, "scanner-desktop-findings.png");
if (existsSync(model)) {
  await scanVia("real model", pick(model), basename(model), basename(model), dirname(model), "scanner-desktop-real-model.png");
} else results.push({ label: "real model", skipped: true });

// A saved JSON report is told apart from a model by content, not by name.
await page.setInputFiles('input[type="file"]', {
  name: "report.dat",
  mimeType: "application/octet-stream",
  buffer: Buffer.from(JSON.stringify(cli("injected.gguf", work))),
});
await page.waitForSelector('text="Showing the report report.dat."');
results.push({ label: "json report with a .dat name", ok: true });
await page.setInputFiles('input[type="file"]', join(work, "notes.txt"));
await page.waitForSelector('[role="alert"]');
results.push({ label: "text file rejected", message: await page.locator('[role="alert"]').innerText() });

if (hfUrl) {
  await page.fill(".url-input", hfUrl);
  const t0 = Date.now();
  await page.click('button:has-text("Scan link")');
  await page.waitForSelector('.paper[aria-label*="huggingface.co"]', { timeout: 180000 });
  const ms = Date.now() - t0;
  const status = (await page.locator(".scan-status").innerText()).replace(/\s+/g, " ");
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByText("download report (JSON)").click()]);
  const mine = JSON.parse(readFileSync(await download.path(), "utf8"));
  const theirs = cli(hfUrl, work);
  const same = JSON.stringify(mine) === JSON.stringify(theirs);
  if (!same) failed = true;
  results.push({ label: "hugging face url", ms, status, parity: same, findings: mine.files[0].findings.length });
}

console.log(JSON.stringify({ results, hosts: Object.fromEntries(hosts), problems }, null, 2));
await browser.close();
preview.kill();
process.exit(failed || problems.length ? 1 : 0);
