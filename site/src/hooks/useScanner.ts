import { useCallback, useEffect, useRef, useState } from "react";
import { ScannerClient } from "../lib/client";
import type { LoadPhase } from "../lib/protocol";
import { MAX_REPORT_BYTES, type ScanDocument, parseReport, parseReportValue } from "../lib/report";
import { ScanError, detectKind, normalizeHfUrl } from "../lib/scan";
import { createScannerWorker } from "../lib/workerFactory";

export interface Done {
  name: string;
  doc: ScanDocument;
  tensors: number | null;
  keys: number | null;
  /** "scan" when holup ran here; "report" when a saved JSON report was opened. */
  via: "scan" | "report";
  remote: boolean;
  /** The report exactly as holup wrote it, for the download button. */
  raw?: unknown;
  read?: number;
  size?: number;
}

export type ScanState =
  | { phase: "idle" }
  | { phase: "busy"; name: string; remote: boolean; step: "load" | "read" | "analyze"; read?: number; size?: number }
  | { phase: "error"; message: string }
  | ({ phase: "done" } & Done);

export type RuntimeState = { phase: LoadPhase | "idle"; detail?: string };

export function useScanner() {
  const [state, setState] = useState<ScanState>({ phase: "idle" });
  const [runtime, setRuntime] = useState<RuntimeState>({ phase: "idle" });
  const client = useRef<ScannerClient | null>(null);
  const warmed = useRef(false);

  const get = useCallback(() => {
    client.current ??= new ScannerClient(createScannerWorker);
    return client.current;
  }, []);

  useEffect(() => () => client.current?.cancel(), []);

  const onLoad = useCallback((phase: LoadPhase, detail?: string) => setRuntime({ phase, detail }), []);

  /** Begin loading the Python runtime early, for example when the pointer reaches the drop zone. */
  const warm = useCallback(() => {
    if (warmed.current) return;
    warmed.current = true;
    setRuntime({ phase: "runtime", detail: "Downloading the Python runtime" });
    get().warm(onLoad);
  }, [get, onLoad]);

  const run = useCallback(
    async (source: Parameters<ScannerClient["scan"]>[0], name: string, remote: boolean) => {
      setState({ phase: "busy", name, remote, step: "load" });
      try {
        const out = await get().scan(source, {
          onLoad,
          onReading: (read, size) => setState({ phase: "busy", name, remote, step: "read", read, size }),
          onAnalyzing: () =>
            setState((s) => (s.phase === "busy" ? { ...s, step: "analyze" } : s)),
        });
        const parsed = parseReportValue(out.report);
        if (!parsed.ok) throw new ScanError("The scanner produced a report this page cannot show.", "internal");
        setState({
          phase: "done",
          name,
          doc: parsed.doc,
          tensors: out.tensors,
          keys: out.keys,
          via: "scan",
          remote,
          raw: out.report,
          read: out.bytesRead,
          size: out.size,
        });
      } catch (e) {
        if (e instanceof ScanError && e.message === "Cancelled.") {
          setState({ phase: "idle" });
          return;
        }
        setState({ phase: "error", message: e instanceof Error ? e.message : String(e) });
      }
    },
    [get, onLoad],
  );

  const scanFile = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      let head: Uint8Array;
      try {
        head = new Uint8Array(await file.slice(0, 64).arrayBuffer());
      } catch {
        setState({ phase: "error", message: "The browser could not read that file." });
        return;
      }
      const kind = detectKind(head);
      if (kind === "gguf") return run({ kind: "file", file }, file.name, false);
      if (kind === "json") {
        if (file.size > MAX_REPORT_BYTES) {
          setState({ phase: "error", message: "That file is over 8 MiB, too large for a scan report." });
          return;
        }
        const result = parseReport(await file.text());
        setState(
          result.ok
            ? { phase: "done", name: file.name, doc: result.doc, tensors: null, keys: null, via: "report", remote: false }
            : { phase: "error", message: `${result.error} Try the output of holup scan model.gguf --format json.` },
        );
        return;
      }
      setState({
        phase: "error",
        message: "That file is neither a GGUF model (it must start with the bytes GGUF) nor a holup JSON report.",
      });
    },
    [run],
  );

  const scanUrl = useCallback(
    async (text: string) => {
      const parsed = normalizeHfUrl(text);
      if (!parsed.ok) {
        setState({ phase: "error", message: parsed.error });
        return;
      }
      await run({ kind: "url", url: parsed.url, display: parsed.display }, parsed.display, true);
    },
    [run],
  );

  const cancel = useCallback(() => {
    client.current?.cancel();
    warmed.current = false;
    setRuntime({ phase: "idle" });
    setState({ phase: "idle" });
  }, []);

  const clear = useCallback(() => setState({ phase: "idle" }), []);

  return { state, runtime, scanFile, scanUrl, cancel, clear, warm };
}
