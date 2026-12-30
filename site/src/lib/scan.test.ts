import { describe, expect, it } from "vitest";
import {
  type ByteReader,
  type Engine,
  type Step,
  type Tail,
  FIRST_CHUNK,
  ScanError,
  detectKind,
  normalizeHfUrl,
  runScan,
} from "./scan";

function memoryReader(size: number): ByteReader & { reads: [number, number][] } {
  const reads: [number, number][] = [];
  return {
    size,
    reads,
    async read(start, end) {
      reads.push([start, end]);
      return new Uint8Array(end - start).fill(7);
    },
  };
}

/** A stand-in for holup: raises "need more" until the prefix reaches `needs`, then is done. */
function fakeEngine(needs: number[]): Engine & { seen: number[] } {
  const seen: number[] = [];
  return {
    seen,
    async scan(prefix): Promise<Step> {
      seen.push(prefix.length);
      const next = needs.find((n) => n > prefix.length);
      return next === undefined
        ? { kind: "done", report: { tool: "holup" }, tensors: 3, keys: 5 }
        : { kind: "more", end: next };
    },
  };
}

function tailEngine(ranges: [number, number][]): Engine & { tails: (Tail | undefined)[] } {
  const tails: (Tail | undefined)[] = [];
  return {
    tails,
    async scan(_prefix, _size, _name, tail): Promise<Step> {
      tails.push(tail);
      return tail
        ? { kind: "done", report: { tool: "holup" }, tensors: 1, keys: 1 }
        : { kind: "tail", ranges };
    },
  };
}

describe("runScan", () => {
  it("fetches the unclaimed ranges holup asks for and counts them", async () => {
    const reader = memoryReader(10 * FIRST_CHUNK);
    const engine = tailEngine([[9 * FIRST_CHUNK, 9 * FIRST_CHUNK + 100], [10 * FIRST_CHUNK - 50, 10 * FIRST_CHUNK]]);
    const out = await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 });
    expect(reader.reads).toEqual([
      [0, FIRST_CHUNK],
      [9 * FIRST_CHUNK, 9 * FIRST_CHUNK + 100],
      [10 * FIRST_CHUNK - 50, 10 * FIRST_CHUNK],
    ]);
    expect(out.bytesRead).toBe(FIRST_CHUNK + 150);
    expect(engine.tails[1]?.starts).toEqual([9 * FIRST_CHUNK, 10 * FIRST_CHUNK - 50]);
    expect(engine.tails[1]?.chunks.map((c) => c.length)).toEqual([100, 50]);
  });

  it("still finishes when the tail cannot be read", async () => {
    const reader = memoryReader(10 * FIRST_CHUNK);
    const real = reader.read.bind(reader);
    reader.read = async (start, end) => {
      if (start > 0) throw new ScanError("offline", "network");
      return real(start, end);
    };
    const engine = tailEngine([[9 * FIRST_CHUNK, 10 * FIRST_CHUNK]]);
    const out = await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 });
    expect(engine.tails[1]).toEqual({ starts: [], chunks: [] });
    expect(out.bytesRead).toBe(FIRST_CHUNK);
  });

  it("rejects an engine that asks for the tail twice", async () => {
    const engine: Engine = { async scan() { return { kind: "tail", ranges: [[0, 1]] }; } };
    await expect(runScan(memoryReader(100), engine, "m.gguf", { maxBytes: 1 << 20 })).rejects.toMatchObject({
      kind: "internal",
    });
  });

  it("scans in one round when the first MiB is enough", async () => {
    const reader = memoryReader(10 * FIRST_CHUNK);
    const engine = fakeEngine([]);
    const out = await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 });
    expect(reader.reads).toEqual([[0, FIRST_CHUNK]]);
    expect(out).toMatchObject({ bytesRead: FIRST_CHUNK, size: 10 * FIRST_CHUNK, tensors: 3, keys: 5 });
  });

  it("reads only what exists in a small file", async () => {
    const reader = memoryReader(960);
    const out = await runScan(reader, fakeEngine([]), "m.gguf", { maxBytes: 256 << 20 });
    expect(reader.reads).toEqual([[0, 960]]);
    expect(out.bytesRead).toBe(960);
  });

  it("grows the prefix, at least doubling, until holup is satisfied", async () => {
    const reader = memoryReader(1 << 30);
    const engine = fakeEngine([FIRST_CHUNK + 1, 3 * FIRST_CHUNK]);
    const progress: number[] = [];
    const out = await runScan(reader, engine, "m.gguf", {
      maxBytes: 256 << 20,
      onProgress: (p) => progress.push(p.read),
    });
    expect(engine.seen).toEqual([FIRST_CHUNK, 2 * FIRST_CHUNK, 4 * FIRST_CHUNK]);
    expect(reader.reads).toEqual([
      [0, FIRST_CHUNK],
      [FIRST_CHUNK, 2 * FIRST_CHUNK],
      [2 * FIRST_CHUNK, 4 * FIRST_CHUNK],
    ]);
    expect(progress).toEqual([FIRST_CHUNK, 2 * FIRST_CHUNK, 4 * FIRST_CHUNK]);
    expect(out.bytesRead).toBe(4 * FIRST_CHUNK);
  });

  it("jumps straight to the offset holup asks for when that is further than doubling", async () => {
    const reader = memoryReader(1 << 30);
    const engine = fakeEngine([50 << 20]);
    await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 });
    expect(engine.seen).toEqual([FIRST_CHUNK, 50 << 20]);
  });

  it("never reads past the end of the file", async () => {
    const size = 3 * FIRST_CHUNK + 5;
    const reader = memoryReader(size);
    const engine = fakeEngine([size]);
    const out = await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 });
    expect(out.bytesRead).toBe(size);
  });

  it("stops with a clear error when holup needs more than the cap", async () => {
    const reader = memoryReader(1 << 30);
    const engine = fakeEngine([FIRST_CHUNK * 2, 300 << 20]);
    const err = await runScan(reader, engine, "m.gguf", { maxBytes: 256 << 20 }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ScanError);
    expect((err as ScanError).kind).toBe("cap");
    expect((err as ScanError).message).toMatch(/256 MiB/);
    expect((err as ScanError).message).toMatch(/holup scan/);
  });

  it("does not fetch past the cap while growing", async () => {
    const reader = memoryReader(1 << 30);
    const engine = fakeEngine([3 << 20, 5 << 20, 9 << 20]);
    await expect(runScan(reader, engine, "m.gguf", { maxBytes: 8 << 20 })).rejects.toMatchObject({ kind: "cap" });
    expect(Math.max(...reader.reads.map(([, end]) => end))).toBeLessThanOrEqual(8 << 20);
  });

  it("rejects a reader that returns the wrong number of bytes", async () => {
    const reader: ByteReader = { size: 100, read: async () => new Uint8Array(3) };
    await expect(runScan(reader, fakeEngine([]), "m.gguf", { maxBytes: 1 << 20 })).rejects.toMatchObject({
      kind: "network",
    });
  });

  it("scans an empty file without reading", async () => {
    const reader = memoryReader(0);
    const out = await runScan(reader, fakeEngine([]), "m.gguf", { maxBytes: 1 << 20 });
    expect(reader.reads).toEqual([]);
    expect(out.bytesRead).toBe(0);
  });
});

const bytes = (s: string) => new TextEncoder().encode(s);

describe("detectKind", () => {
  it("recognizes a GGUF by its magic, whatever the file is called", () => {
    expect(detectKind(bytes("GGUF\u0003\u0000\u0000\u0000"))).toBe("gguf");
  });
  it("recognizes a JSON document, with a BOM or leading space", () => {
    expect(detectKind(bytes('{"tool":"holup"}'))).toBe("json");
    expect(detectKind(bytes('  \n\t{"a":1}'))).toBe("json");
    expect(detectKind(new Uint8Array([0xef, 0xbb, 0xbf, 0x7b]))).toBe("json");
  });
  it("gives up on anything else", () => {
    expect(detectKind(bytes("hello"))).toBe("unknown");
    expect(detectKind(bytes("GGU"))).toBe("unknown");
    expect(detectKind(new Uint8Array(0))).toBe("unknown");
    expect(detectKind(bytes("[1,2]"))).toBe("unknown");
  });
  it("prefers the magic over a JSON-looking rest", () => {
    expect(detectKind(bytes("GGUF{"))).toBe("gguf");
  });
});

describe("normalizeHfUrl", () => {
  const url = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q6_K.gguf";

  it("keeps a resolve URL and drops the query and fragment", () => {
    expect(normalizeHfUrl(`${url}?download=true#x`)).toEqual({ ok: true, url, display: url });
  });
  it("turns a blob URL into a resolve URL", () => {
    expect(normalizeHfUrl(url.replace("/resolve/", "/blob/"))).toEqual({ ok: true, url, display: url });
  });
  it("accepts hf:// with a path, with and without a revision", () => {
    expect(normalizeHfUrl("hf://unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q6_K.gguf")).toEqual({
      ok: true,
      url,
      display: "hf://unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q6_K.gguf",
    });
    const pinned = normalizeHfUrl("hf://a/b@v1.0/sub/dir/m.GGUF");
    expect(pinned).toEqual({
      ok: true,
      url: "https://huggingface.co/a/b/resolve/v1.0/sub/dir/m.GGUF",
      display: "hf://a/b@v1.0/sub/dir/m.GGUF",
    });
  });
  it("keeps an encoded revision such as refs/pr/1", () => {
    const r = normalizeHfUrl("https://huggingface.co/a/b/resolve/refs%2Fpr%2F1/m.gguf");
    expect(r).toMatchObject({ ok: true, url: "https://huggingface.co/a/b/resolve/refs%2Fpr%2F1/m.gguf" });
  });
  it("trims whitespace", () => {
    expect(normalizeHfUrl(`  ${url}\n`)).toMatchObject({ ok: true, url });
  });
  it.each([
    ["", /Paste/],
    ["not a url", /not a URL/],
    ["http://huggingface.co/a/b/resolve/main/m.gguf", /https/],
    ["https://example.com/a/b/resolve/main/m.gguf", /huggingface\.co only/],
    ["https://huggingface.co.evil.com/a/b/resolve/main/m.gguf", /huggingface\.co only/],
    ["https://user:pw@huggingface.co/a/b/resolve/main/m.gguf", /huggingface\.co only/],
    ["https://huggingface.co:8443/a/b/resolve/main/m.gguf", /huggingface\.co only/],
    ["https://huggingface.co/a/b", /not a file link/],
    ["https://huggingface.co/a/b/tree/main/m.gguf", /not a file link/],
    ["https://huggingface.co/a/b/resolve/main/model.bin", /\.gguf/],
    ["https://huggingface.co/a/b/resolve/main/", /file path|\.gguf/],
    ["https://huggingface.co/a/b/resolve/main/../x.gguf", /file path|\.gguf/],
    ["hf://a/b", /file path/],
    ["hf://a/b/*.gguf", /patterns/],
    ["hf://onlyorg", /hf:\/\//],
    ["hf://a/b@/m.gguf", /hf:\/\//],
  ])("rejects %j", (input, message) => {
    const r = normalizeHfUrl(input);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(message);
  });
});
