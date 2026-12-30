import { openHttpReader, fileReader } from "./readers";
import {
  type ByteReader,
  type Engine,
  type Progress,
  type ScanOutcome,
  MAX_FILE_BYTES,
  MAX_URL_BYTES,
  ScanError,
  type ErrorKind,
  runScan,
} from "./scan";

/** Messages from the page to the worker. */
export type ToWorker =
  | { type: "warm" }
  | { type: "scan"; id: number; source: { kind: "file"; file: File } | { kind: "url"; url: string; display: string } };

export type LoadPhase = "runtime" | "packages" | "holup" | "ready" | "failed";

/** Messages from the worker to the page. */
export type FromWorker =
  | { type: "load"; phase: LoadPhase; detail?: string }
  | { type: "reading"; id: number; read: number; size: number }
  | { type: "analyzing"; id: number }
  | ({ type: "result"; id: number } & ScanOutcome)
  | { type: "error"; id: number; kind: ErrorKind; message: string };

export interface HandlerDeps {
  post: (message: FromWorker) => void;
  /** Load Pyodide and holup once; later calls reuse the first result. */
  engine: (onLoad: (phase: LoadPhase, detail?: string) => void) => Promise<Engine>;
  doFetch?: typeof fetch;
  maxFileBytes?: number;
  maxUrlBytes?: number;
}

function describe(e: unknown): { kind: ErrorKind; message: string } {
  if (e instanceof ScanError) return { kind: e.kind, message: e.message };
  const text = e instanceof Error ? e.message : String(e);
  return { kind: "internal", message: `The scanner failed: ${text.split("\n").slice(-2).join(" ").slice(0, 300)}` };
}

/** Handle one message from the page. Never throws: a failure is posted as an error message. */
export async function handleMessage(msg: ToWorker, deps: HandlerDeps): Promise<void> {
  const { post } = deps;
  const onLoad = (phase: LoadPhase, detail?: string) => post({ type: "load", phase, detail });
  if (msg.type === "warm") {
    try {
      await deps.engine(onLoad);
    } catch (e) {
      onLoad("failed", describe(e).message);
    }
    return;
  }
  const { id, source } = msg;
  try {
    let reader: ByteReader;
    let maxBytes: number;
    let name: string;
    if (source.kind === "file") {
      reader = fileReader(source.file);
      maxBytes = deps.maxFileBytes ?? MAX_FILE_BYTES;
      name = source.file.name;
    } else {
      maxBytes = deps.maxUrlBytes ?? MAX_URL_BYTES;
      reader = await openHttpReader(source.url, maxBytes, deps.doFetch);
      name = source.display;
    }
    const engine = await deps.engine(onLoad);
    const outcome = await runScan(reader, engine, name, {
      maxBytes,
      onProgress: (p: Progress) => post({ type: "reading", id, ...p }),
    });
    post({ type: "analyzing", id });
    post({ type: "result", id, ...outcome });
  } catch (e) {
    post({ type: "error", id, ...describe(e) });
  }
}
