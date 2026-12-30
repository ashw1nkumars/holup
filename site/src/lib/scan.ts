/** The scan loop and the input checks. Pure: no DOM, no Pyodide, so tests can fake both sides. */

export const FIRST_CHUNK = 1 << 20;
export const MAX_FILE_BYTES = 256 << 20;
export const MAX_URL_BYTES = 128 << 20;

export type Source = { kind: "file"; file: File } | { kind: "url"; url: string; display: string };

/** What a reader hands the loop: the file's true size and any byte range of it. */
export interface ByteReader {
  size: number;
  read(start: number, end: number): Promise<Uint8Array>;
}

/** One call into holup: it needs bytes up to `end`, wants byte ranges that no tensor claims, or is done. */
export type Step =
  | { kind: "more"; end: number }
  | { kind: "tail"; ranges: [number, number][] }
  | { kind: "done"; report: unknown; tensors: number; keys: number };

/** The byte ranges holup asked for to look for hidden payloads: where each starts, and its bytes. */
export interface Tail {
  starts: number[];
  chunks: Uint8Array[];
}

export interface Engine {
  scan(prefix: Uint8Array, size: number, name: string, tail?: Tail): Promise<Step>;
}

export interface ScanOutcome {
  report: unknown;
  tensors: number;
  keys: number;
  bytesRead: number;
  size: number;
}

export type ErrorKind = "cap" | "input" | "network" | "access" | "internal";

export class ScanError extends Error {
  constructor(
    message: string,
    readonly kind: ErrorKind,
  ) {
    super(message);
    this.name = "ScanError";
  }
}

export interface Progress {
  read: number;
  size: number;
}

export interface LoopOptions {
  maxBytes: number;
  firstChunk?: number;
  onProgress?: (p: Progress) => void;
  signal?: AbortSignal;
}

function mib(n: number): string {
  return `${Math.round(n / (1 << 20))} MiB`;
}

/** Fetch the ranges holup wants. A range that cannot be read is left out, and holup reports it. */
async function readTail(reader: ByteReader, ranges: [number, number][], signal?: AbortSignal): Promise<Tail> {
  const tail: Tail = { starts: [], chunks: [] };
  for (const [start, end] of ranges) {
    signal?.throwIfAborted();
    try {
      const bytes = await reader.read(start, end);
      if (bytes.length !== end - start) break;
      tail.starts.push(start);
      tail.chunks.push(bytes);
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") throw e;
      break;
    }
  }
  return tail;
}

/**
 * Read a prefix, ask holup to parse it, and grow the prefix while holup asks for more. When the
 * file has bytes no tensor claims, holup then names the ranges it wants to inspect for hidden
 * payloads; they are fetched once and counted in `bytesRead`. The prefix at least doubles each
 * round and never passes `maxBytes`.
 */
export async function runScan(
  reader: ByteReader,
  engine: Engine,
  name: string,
  opts: LoopOptions,
): Promise<ScanOutcome> {
  const { size } = reader;
  const first = opts.firstChunk ?? FIRST_CHUNK;
  let prefix = new Uint8Array(0);
  let want = Math.min(size, first, opts.maxBytes);
  let tail: Tail | undefined;
  let tailBytes = 0;
  for (;;) {
    opts.signal?.throwIfAborted();
    if (want > prefix.length) {
      const data = await reader.read(prefix.length, want);
      if (data.length !== want - prefix.length) {
        throw new ScanError(`The source returned ${data.length} bytes where ${want - prefix.length} were expected.`, "network");
      }
      const grown = new Uint8Array(want);
      grown.set(prefix, 0);
      grown.set(data, prefix.length);
      prefix = grown;
      opts.onProgress?.({ read: prefix.length, size });
    }
    const step = await engine.scan(prefix, size, name, tail);
    if (step.kind === "done") {
      const bytesRead = prefix.length + tailBytes;
      return { report: step.report, tensors: step.tensors, keys: step.keys, bytesRead, size };
    }
    if (step.kind === "tail") {
      if (tail) throw new ScanError("The scanner asked for the same byte ranges twice.", "internal");
      tail = await readTail(reader, step.ranges, opts.signal);
      tailBytes = tail.chunks.reduce((n, c) => n + c.length, 0);
      opts.onProgress?.({ read: prefix.length + tailBytes, size });
      continue;
    }
    if (step.end > opts.maxBytes) {
      throw new ScanError(
        `The metadata of this file runs past ${mib(opts.maxBytes)}, the most this page reads. ` +
          "Scan it with the command line tool instead: holup scan <file>.",
        "cap",
      );
    }
    want = Math.min(size, opts.maxBytes, Math.max(step.end, prefix.length * 2));
  }
}

const GGUF_MAGIC = [0x47, 0x47, 0x55, 0x46];

export type Detected = "gguf" | "json" | "unknown";

/** Tell a model from a report by content. The extension is never consulted. */
export function detectKind(head: Uint8Array): Detected {
  if (head.length >= 4 && GGUF_MAGIC.every((b, i) => head[i] === b)) return "gguf";
  let i = 0;
  if (head[0] === 0xef && head[1] === 0xbb && head[2] === 0xbf) i = 3;
  while (i < head.length && [0x20, 0x09, 0x0a, 0x0d].includes(head[i])) i += 1;
  return head[i] === 0x7b ? "json" : "unknown";
}

export type UrlResult = { ok: true; url: string; display: string } | { ok: false; error: string };

const SEGMENT = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const HF_FORMS =
  "Use https://huggingface.co/ORG/REPO/resolve/REV/FILE.gguf, a /blob/ link, or hf://ORG/REPO/FILE.gguf.";

function fail(error: string): UrlResult {
  return { ok: false, error };
}

function build(org: string, repo: string, rev: string, path: string[]): string {
  const file = path.map((p) => encodeURIComponent(p)).join("/");
  return `https://huggingface.co/${org}/${repo}/resolve/${encodeURIComponent(rev)}/${file}`;
}

function checkPath(path: string[]): string | null {
  if (path.length === 0 || path.some((p) => p === "" || p === "." || p === "..")) {
    return "The URL has no file path. " + HF_FORMS;
  }
  if (path.some((p) => /[*?[\]]/.test(p))) {
    return "Name one file; patterns such as *.gguf are not supported here. " + HF_FORMS;
  }
  if (!path[path.length - 1].toLowerCase().endsWith(".gguf")) {
    return "The URL does not point at a .gguf file. " + HF_FORMS;
  }
  return null;
}

function decode(parts: string[]): string[] | null {
  try {
    return parts.map(decodeURIComponent);
  } catch {
    return null;
  }
}

/**
 * Turn what a person pastes into the https resolve URL to fetch, plus the name to show.
 * Only huggingface.co is accepted; a /blob/ link becomes /resolve/; query and fragment are dropped.
 */
export function normalizeHfUrl(input: string): UrlResult {
  const text = input.trim();
  if (text === "") return fail("Paste a Hugging Face file URL.");

  if (/^hf:\/\//i.test(text)) {
    const rest = text.slice(5).split(/[?#]/)[0];
    const [org, repoPart, ...pathParts] = rest.split("/");
    const [repo, ...at] = (repoPart ?? "").split("@");
    const rev = at.length ? decode([at.join("@")])?.[0] : "main";
    if (!SEGMENT.test(org ?? "") || !SEGMENT.test(repo ?? "") || !rev || rev.length > 256) {
      return fail("That hf:// link is not hf://ORG/REPO[@REVISION]/FILE.gguf.");
    }
    const path = decode(pathParts);
    const bad = path ? checkPath(path) : "The file path is not valid.";
    if (bad || !path) return fail(bad ?? "The file path is not valid.");
    return { ok: true, url: build(org, repo, rev, path), display: `hf://${org}/${repo}${at.length ? `@${rev}` : ""}/${path.join("/")}` };
  }

  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return fail("That is not a URL. " + HF_FORMS);
  }
  if (url.protocol !== "https:") return fail("Only https:// links are fetched.");
  if (url.hostname !== "huggingface.co" || url.port !== "" || url.username || url.password) {
    return fail("This page fetches from huggingface.co only. For other hosts use the command line tool.");
  }
  const parts = url.pathname.split("/").slice(1);
  const [org, repo, kind, revRaw, ...rest] = parts;
  if (!SEGMENT.test(org ?? "") || !SEGMENT.test(repo ?? "") || (kind !== "resolve" && kind !== "blob") || !revRaw) {
    return fail("That is not a file link. " + HF_FORMS);
  }
  const decoded = decode([revRaw, ...rest]);
  if (!decoded) return fail("The URL has a bad percent escape.");
  const [rev, ...path] = decoded;
  const bad = checkPath(path);
  if (bad) return fail(bad);
  const resolved = build(org, repo, rev, path);
  return { ok: true, url: resolved, display: resolved };
}
