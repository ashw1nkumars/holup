import { describe, expect, it } from "vitest";
import { fileReader, isHfHost, openHttpReader } from "./readers";
import { FIRST_CHUNK, ScanError } from "./scan";

const TOTAL = 5 * FIRST_CHUNK;

/** A fake huggingface.co: honours Range, reports Content-Range, and can misbehave. */
function fakeFetch(opts: { status?: number; ignoreRange?: boolean; host?: string; noContentRange?: boolean } = {}) {
  const calls: string[] = [];
  const fn = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const range = new Headers(init?.headers).get("Range") ?? "";
    calls.push(range);
    const m = /^bytes=(\d+)-(\d+)$/.exec(range)!;
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), TOTAL - 1);
    const body = new Uint8Array(end - start + 1).map((_, i) => (start + i) % 251);
    const status = opts.status ?? (opts.ignoreRange ? 200 : 206);
    const headers: Record<string, string> = {};
    if (!opts.noContentRange) headers["Content-Range"] = `bytes ${start}-${end}/${TOTAL}`;
    const res = new Response(status === 206 || status === 200 ? body : "nope", { status, headers });
    Object.defineProperty(res, "url", { value: `https://${opts.host ?? "cdn-lfs.hf.co"}/file?sig=1` });
    void input;
    return res;
  }) as typeof fetch;
  return { fn, calls };
}

const URL_ = "https://huggingface.co/a/b/resolve/main/m.gguf";

describe("fileReader", () => {
  it("slices the file", async () => {
    const r = fileReader(new Blob([new Uint8Array([1, 2, 3, 4, 5])]));
    expect(r.size).toBe(5);
    expect([...(await r.read(1, 4))]).toEqual([2, 3, 4]);
  });
});

describe("openHttpReader", () => {
  it("learns the size from the first ranged request and serves it from memory", async () => {
    const { fn, calls } = fakeFetch();
    const r = await openHttpReader(URL_, 128 << 20, fn);
    expect(r.size).toBe(TOTAL);
    expect(calls).toEqual([`bytes=0-${FIRST_CHUNK - 1}`]);
    const first = await r.read(0, FIRST_CHUNK);
    expect(first.length).toBe(FIRST_CHUNK);
    expect(calls.length).toBe(1);
  });

  it("fetches only the missing range when asked for more", async () => {
    const { fn, calls } = fakeFetch();
    const r = await openHttpReader(URL_, 128 << 20, fn);
    const more = await r.read(FIRST_CHUNK, 2 * FIRST_CHUNK);
    expect(calls[1]).toBe(`bytes=${FIRST_CHUNK}-${2 * FIRST_CHUNK - 1}`);
    expect(more[0]).toBe(FIRST_CHUNK % 251);
  });

  it("refuses a server that ignores the range instead of downloading the file", async () => {
    const { fn } = fakeFetch({ ignoreRange: true });
    await expect(openHttpReader(URL_, 128 << 20, fn)).rejects.toThrow(/ignored the byte range/);
  });

  it("points gated and private files at the command line", async () => {
    for (const status of [401, 403]) {
      const { fn } = fakeFetch({ status });
      const err = await openHttpReader(URL_, 128 << 20, fn).catch((e: unknown) => e);
      expect(err).toBeInstanceOf(ScanError);
      expect((err as ScanError).kind).toBe("access");
      expect((err as ScanError).message).toMatch(/HF_TOKEN/);
    }
  });

  it("reports a missing file", async () => {
    const { fn } = fakeFetch({ status: 404 });
    await expect(openHttpReader(URL_, 128 << 20, fn)).rejects.toMatchObject({ kind: "input" });
  });

  it("rejects a redirect to a host that is not Hugging Face", async () => {
    const { fn } = fakeFetch({ host: "evil.example.com" });
    await expect(openHttpReader(URL_, 128 << 20, fn)).rejects.toThrow(/redirected away/);
  });

  it("needs the Content-Range header", async () => {
    const { fn } = fakeFetch({ noContentRange: true });
    await expect(openHttpReader(URL_, 128 << 20, fn)).rejects.toThrow(/Content-Range/);
  });

  it("turns a network failure into a readable error", async () => {
    const fn = (async () => {
      throw new TypeError("Failed to fetch");
    }) as typeof fetch;
    await expect(openHttpReader(URL_, 128 << 20, fn)).rejects.toMatchObject({ kind: "network" });
  });
});

describe("isHfHost", () => {
  it("allows Hugging Face and its CDN only", () => {
    for (const h of ["huggingface.co", "cdn-lfs.huggingface.co", "us.aws.cdn.hf.co", "hf.co"]) {
      expect(isHfHost(h)).toBe(true);
    }
    for (const h of ["evil.com", "huggingface.co.evil.com", "nothf.co", "xhuggingface.co"]) {
      expect(isHfHost(h)).toBe(false);
    }
  });
});
