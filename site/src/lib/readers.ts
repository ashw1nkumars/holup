import { type ByteReader, FIRST_CHUNK, ScanError } from "./scan";

/** A local file. The browser reads slices on demand; nothing leaves the machine. */
export function fileReader(file: Blob): ByteReader {
  return {
    size: file.size,
    async read(start, end) {
      try {
        return new Uint8Array(await file.slice(start, end).arrayBuffer());
      } catch {
        throw new ScanError("The browser could not read that file.", "input");
      }
    },
  };
}

const HF_HOST = /^(?:[a-z0-9-]+\.)*(?:huggingface\.co|hf\.co)$/;

/** Hosts a Hugging Face file may be served from after the redirect. */
export function isHfHost(host: string): boolean {
  return HF_HOST.test(host);
}

interface Chunk {
  bytes: Uint8Array;
  total: number;
}

const CLI_HINT = "For private or gated files use the command line tool: HF_TOKEN=... holup scan hf://ORG/REPO/FILE.gguf";

function parseContentRange(value: string | null): { start: number; end: number; total: number } | null {
  const m = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(value ?? "");
  return m ? { start: Number(m[1]), end: Number(m[2]), total: Number(m[3]) } : null;
}

async function fetchRange(
  url: string,
  start: number,
  end: number,
  doFetch: typeof fetch,
  signal?: AbortSignal,
): Promise<Chunk> {
  let res: Response;
  try {
    res = await doFetch(url, {
      headers: { Range: `bytes=${start}-${end - 1}` },
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ScanError(
      "Could not fetch that file from Hugging Face. Check the link and your connection, or use the command line tool.",
      "network",
    );
  }
  const finalHost = new URL(res.url || url).hostname;
  if (!isHfHost(finalHost)) {
    await res.body?.cancel();
    throw new ScanError("The download was redirected away from Hugging Face, so it was not read.", "network");
  }
  if (res.status === 401 || res.status === 403) {
    await res.body?.cancel();
    throw new ScanError("That file is private or gated, and a web page cannot sign in. " + CLI_HINT, "access");
  }
  if (res.status === 404) {
    await res.body?.cancel();
    throw new ScanError("Hugging Face has no file at that link. Check the repository, revision and file name.", "input");
  }
  if (res.status === 429) {
    await res.body?.cancel();
    throw new ScanError("Hugging Face is rate limiting this browser. Wait a minute and try again.", "network");
  }
  if (res.status === 416) {
    await res.body?.cancel();
    const m = /^bytes \*\/(\d+)$/.exec(res.headers.get("Content-Range") ?? "");
    if (m && Number(m[1]) === 0) return { bytes: new Uint8Array(0), total: 0 };
    throw new ScanError("The server rejected the byte range it was asked for.", "network");
  }
  if (res.status !== 206) {
    await res.body?.cancel();
    throw new ScanError(
      res.status === 200
        ? "The server ignored the byte range and would send the whole file, so it was not read."
        : `Hugging Face answered with status ${res.status}.`,
      "network",
    );
  }
  const range = parseContentRange(res.headers.get("Content-Range"));
  if (!range || range.start !== start || range.end - range.start + 1 > end - start) {
    await res.body?.cancel();
    throw new ScanError("The server's Content-Range header was missing or did not match the request.", "network");
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.length !== range.end - range.start + 1) {
    throw new ScanError("The download ended early.", "network");
  }
  return { bytes, total: range.total };
}

/**
 * A remote file read by byte ranges. Opening it makes the first request, which also reveals the
 * file's size, so a refusal (gated, missing) is reported before any scanning starts.
 */
export async function openHttpReader(
  url: string,
  maxBytes: number,
  doFetch: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<ByteReader> {
  const first = await fetchRange(url, 0, Math.max(1, Math.min(FIRST_CHUNK, maxBytes)), doFetch, signal);
  const size = first.total;
  return {
    size,
    async read(start, end) {
      if (end <= first.bytes.length) return first.bytes.slice(start, end);
      const from = Math.max(start, first.bytes.length);
      const chunk = await fetchRange(url, from, end, doFetch, signal);
      if (chunk.total !== size) {
        throw new ScanError("The file changed while it was being read.", "network");
      }
      if (from === start) return chunk.bytes;
      return concat(first.bytes.slice(start), chunk.bytes);
    },
  };
}

function concat(a: Uint8Array, b: Uint8Array): Uint8Array {
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}
