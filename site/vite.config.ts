import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The Pages workflow builds with `--base=/holup/`. Locally the site is served from "/".
export default defineConfig({
  plugins: [react()],
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
