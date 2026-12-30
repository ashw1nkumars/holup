import { describe, expect, it } from "vitest";
import { type FromWorker, type HandlerDeps, type ToWorker, handleMessage } from "./protocol";
import { ScannerClient, type WorkerLike } from "./client";
import { type Engine, FIRST_CHUNK, type Step } from "./scan";

function engineNeeding(...needs: number[]): Engine {
  return {
    async scan(prefix): Promise<Step> {
      const next = needs.find((n) => n > prefix.length);
      return next === undefined
        ? { kind: "done", report: { tool: "holup", version: "9", files: [] }, tensors: 2, keys: 4 }
        : { kind: "more", end: next };
    },
  };
}

function run(msg: ToWorker, deps: Partial<HandlerDeps> & { engine: HandlerDeps["engine"] }) {
  const out: FromWorker[] = [];
  const done = handleMessage(msg, { post: (m) => out.push(m), ...deps });
  return { out, done };
}

const file = (n: number) => new File([new Uint8Array(n)], "m.gguf");

describe("worker protocol", () => {
  it("answers a file scan with progress, then the result", async () => {
    const { out, done } = run(
      { type: "scan", id: 4, source: { kind: "file", file: file(3 * FIRST_CHUNK) } },
      {
        engine: async (onLoad) => {
          onLoad("ready");
          return engineNeeding(FIRST_CHUNK + 1);
        },
      },
    );
    await done;
    expect(out.map((m) => m.type)).toEqual(["load", "reading", "reading", "analyzing", "result"]);
    const result = out[out.length - 1];
    expect(result).toMatchObject({ type: "result", id: 4, tensors: 2, keys: 4, bytesRead: 2 * FIRST_CHUNK });
    expect(out.filter((m) => m.type === "reading")).toEqual([
      { type: "reading", id: 4, read: FIRST_CHUNK, size: 3 * FIRST_CHUNK },
      { type: "reading", id: 4, read: 2 * FIRST_CHUNK, size: 3 * FIRST_CHUNK },
    ]);
  });

  it("reports the cap as a cap error", async () => {
    const { out, done } = run(
      { type: "scan", id: 1, source: { kind: "file", file: file(4 * FIRST_CHUNK) } },
      { engine: async () => engineNeeding(3 * FIRST_CHUNK), maxFileBytes: 2 * FIRST_CHUNK },
    );
    await done;
    expect(out[out.length - 1]).toMatchObject({ type: "error", id: 1, kind: "cap" });
  });

  it("never throws when the runtime fails to load", async () => {
    const { out, done } = run(
      { type: "scan", id: 2, source: { kind: "file", file: file(10) } },
      {
        engine: async () => {
          throw new Error("PythonError: boom\nTraceback\n  detail");
        },
      },
    );
    await done;
    const last = out[out.length - 1];
    expect(last).toMatchObject({ type: "error", id: 2, kind: "internal" });
    expect((last as { message: string }).message).toMatch(/The scanner failed/);
  });

  it("scans a URL through ranged fetches", async () => {
    const total = 2 * FIRST_CHUNK;
    const doFetch = (async (_u: RequestInfo | URL, init?: RequestInit) => {
      const m = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get("Range") ?? "")!;
      const start = Number(m[1]);
      const end = Math.min(Number(m[2]), total - 1);
      const res = new Response(new Uint8Array(end - start + 1), {
        status: 206,
        headers: { "Content-Range": `bytes ${start}-${end}/${total}` },
      });
      Object.defineProperty(res, "url", { value: "https://us.aws.cdn.hf.co/x" });
      return res;
    }) as typeof fetch;
    const { out, done } = run(
      { type: "scan", id: 3, source: { kind: "url", url: "https://huggingface.co/a/b/resolve/main/m.gguf", display: "shown" } },
      { engine: async () => engineNeeding(FIRST_CHUNK + 1), doFetch },
    );
    await done;
    expect(out[out.length - 1]).toMatchObject({ type: "result", id: 3, size: total, bytesRead: total });
  });

  it("warms the runtime and reports a load failure", async () => {
    const ok = run({ type: "warm" }, {
      engine: async (onLoad) => {
        onLoad("runtime", "x");
        onLoad("ready");
        return engineNeeding();
      },
    });
    await ok.done;
    expect(ok.out).toEqual([
      { type: "load", phase: "runtime", detail: "x" },
      { type: "load", phase: "ready", detail: undefined },
    ]);
    const bad = run({ type: "warm" }, {
      engine: async () => {
        throw new Error("offline");
      },
    });
    await bad.done;
    expect(bad.out[0]).toMatchObject({ type: "load", phase: "failed" });
  });
});

class FakeWorker implements WorkerLike {
  sent: ToWorker[] = [];
  terminated = false;
  onmessage: WorkerLike["onmessage"] = null;
  onerror: WorkerLike["onerror"] = null;
  postMessage(m: ToWorker) {
    this.sent.push(m);
  }
  terminate() {
    this.terminated = true;
  }
  emit(m: FromWorker) {
    this.onmessage?.({ data: m } as MessageEvent<FromWorker>);
  }
}

describe("ScannerClient", () => {
  it("resolves with the outcome and forwards progress", async () => {
    const w = new FakeWorker();
    const client = new ScannerClient(() => w);
    const reads: number[] = [];
    const p = client.scan({ kind: "file", file: file(1) }, { onReading: (r) => reads.push(r) });
    expect(w.sent[0]).toMatchObject({ type: "scan", id: 1 });
    w.emit({ type: "reading", id: 1, read: 5, size: 9 });
    w.emit({ type: "reading", id: 99, read: 7, size: 9 }); // a stale scan is ignored
    w.emit({ type: "result", id: 1, report: { a: 1 }, tensors: 1, keys: 2, bytesRead: 5, size: 9 });
    await expect(p).resolves.toEqual({ report: { a: 1 }, tensors: 1, keys: 2, bytesRead: 5, size: 9 });
    expect(reads).toEqual([5]);
  });

  it("rejects with the worker's error kind and allows the next scan", async () => {
    const w = new FakeWorker();
    const client = new ScannerClient(() => w);
    const p = client.scan({ kind: "file", file: file(1) });
    w.emit({ type: "error", id: 1, kind: "access", message: "gated" });
    await expect(p).rejects.toMatchObject({ kind: "access", message: "gated" });
    const q = client.scan({ kind: "file", file: file(1) });
    expect(w.sent[1]).toMatchObject({ id: 2 });
    w.emit({ type: "result", id: 2, report: {}, tensors: 0, keys: 0, bytesRead: 0, size: 0 });
    await q;
  });

  it("refuses a second scan while one runs, and cancel ends the worker", async () => {
    const w = new FakeWorker();
    const client = new ScannerClient(() => w);
    const p = client.scan({ kind: "file", file: file(1) });
    await expect(client.scan({ kind: "file", file: file(1) })).rejects.toThrow(/already running/);
    client.cancel();
    expect(w.terminated).toBe(true);
    await expect(p).rejects.toThrow("Cancelled.");
  });

  it("routes load messages to the scan, or to the warm listener when idle", () => {
    const w = new FakeWorker();
    const client = new ScannerClient(() => w);
    const phases: string[] = [];
    client.warm((phase) => phases.push(phase));
    expect(w.sent[0]).toEqual({ type: "warm" });
    w.emit({ type: "load", phase: "packages" });
    expect(phases).toEqual(["packages"]);
  });
});
