import glue from "../../python/browser_scan.py?raw";
import wheel from "../generated/wheel.json";
import type { LoadPhase } from "../lib/protocol";
import { PYODIDE_BASE, PYODIDE_INTEGRITY, PYODIDE_MODULE, PYODIDE_PACKAGES } from "../lib/runtime";
import { type Engine, ScanError, type Step } from "../lib/scan";

interface PyodideApi {
  loadPackage(names: string[], options?: { messageCallback?: () => void }): Promise<unknown>;
  unpackArchive(data: ArrayBuffer, format: string): void;
  runPython(code: string): unknown;
  globals: {
    get(name: string): (prefix: Uint8Array, size: number, name: string, starts?: number[], chunks?: Uint8Array[]) => string;
  };
}

interface PyodideModule {
  loadPyodide(options: { indexURL: string }): Promise<PyodideApi>;
}

function hex(buf: ArrayBuffer): string {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Fetch pyodide.mjs with Subresource Integrity, then run exactly the bytes that were checked. */
async function importVerified(): Promise<PyodideModule> {
  let res: Response;
  try {
    res = await fetch(PYODIDE_MODULE, { integrity: PYODIDE_INTEGRITY, credentials: "omit" });
  } catch {
    throw new ScanError("Could not load the Python runtime from the CDN, or its checksum did not match.", "network");
  }
  if (!res.ok) throw new ScanError(`The Python runtime download failed with status ${res.status}.`, "network");
  const url = URL.createObjectURL(new Blob([await res.arrayBuffer()], { type: "text/javascript" }));
  try {
    return (await import(/* @vite-ignore */ url)) as PyodideModule;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function fetchWheel(): Promise<ArrayBuffer> {
  const res = await fetch(new URL(`${import.meta.env.BASE_URL}wheel/${wheel.file}`, import.meta.url), { credentials: "omit" });
  if (!res.ok) throw new ScanError(`The holup package download failed with status ${res.status}.`, "network");
  const data = await res.arrayBuffer();
  if (hex(await crypto.subtle.digest("SHA-256", data)) !== wheel.sha256) {
    throw new ScanError("The holup package did not match the checksum this page was built with.", "internal");
  }
  return data;
}

export async function loadEngine(onLoad: (phase: LoadPhase, detail?: string) => void): Promise<Engine> {
  onLoad("runtime", "Downloading the Python runtime");
  const mod = await importVerified();
  const py = await mod.loadPyodide({ indexURL: `${PYODIDE_BASE}/` });
  onLoad("packages", "Installing jinja2");
  await py.loadPackage(PYODIDE_PACKAGES, { messageCallback: () => {} });
  onLoad("holup", `Installing holup ${wheel.version}`);
  py.unpackArchive(await fetchWheel(), "wheel");
  py.runPython(glue);
  const scan = py.globals.get("scan");
  onLoad("ready");
  return {
    async scan(prefix, size, name, tail): Promise<Step> {
      const out = JSON.parse(scan(prefix, size, name, tail?.starts, tail?.chunks)) as {
        more?: number;
        tail?: [number, number][];
        report?: unknown;
        tensors?: number;
        keys?: number;
      };
      if (typeof out.more === "number") return { kind: "more", end: out.more };
      if (Array.isArray(out.tail)) return { kind: "tail", ranges: out.tail };
      return { kind: "done", report: out.report, tensors: out.tensors ?? 0, keys: out.keys ?? 0 };
    },
  };
}
