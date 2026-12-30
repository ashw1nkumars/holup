import react from "@vitejs/plugin-react";
import { type Plugin } from "vite";
import { defineConfig } from "vitest/config";

// What the page may load. The scanner needs the pinned Pyodide CDN (script, wasm and packages)
// and, for the link box, Hugging Face and the hosts its files redirect to. Nothing else.
const CSP = [
  "default-src 'none'",
  "script-src 'self' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net",
  "worker-src 'self' blob:",
  "connect-src 'self' https://cdn.jsdelivr.net https://huggingface.co https://*.huggingface.co https://*.hf.co",
  "style-src 'self'",
  "font-src 'self'",
  "img-src 'self' data:",
  "base-uri 'none'",
  "form-action 'none'",
  "object-src 'none'",
].join("; ");

// Built pages only: the dev server injects inline scripts that this policy would block.
function contentSecurityPolicy(): Plugin {
  return {
    name: "holup-csp",
    transformIndexHtml: {
      order: "pre",
      handler: (html, ctx) =>
        html.replace(
          "<!--csp-->",
          ctx.server ? "" : `<meta http-equiv="Content-Security-Policy" content="${CSP}" />`,
        ),
    },
  };
}

// The Pages workflow builds with `--base=/holup/`. Locally the site is served from "/".
export default defineConfig({
  plugins: [react(), contentSecurityPolicy()],
  worker: { format: "es" },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
