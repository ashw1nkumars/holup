import { type FormEvent, useId, useRef, useState } from "react";
import type { RuntimeState, ScanState } from "../hooks/useScanner";
import { formatBytes } from "../lib/report";
import { UploadIcon } from "./Icons";

interface Props {
  state: ScanState;
  runtime: RuntimeState;
  onFile: (file: File | undefined) => void;
  onUrl: (text: string) => void;
  onCancel: () => void;
  onWarm: () => void;
}

const LOAD_TEXT: Record<string, string> = {
  idle: "Starting",
  runtime: "Downloading the Python runtime (about 10 MB, once)",
  packages: "Installing jinja2",
  holup: "Installing holup",
  ready: "Runtime ready",
};

function busyText(state: Extract<ScanState, { phase: "busy" }>, runtime: RuntimeState): string {
  if (state.step === "analyze") return "Running holup";
  if (state.step === "read" && state.read !== undefined && state.size !== undefined) {
    const where = state.remote ? "fetched from huggingface.co" : "read in this browser";
    return `${formatBytes(state.read)} of ${formatBytes(state.size)} ${where}`;
  }
  return runtime.phase === "ready" || runtime.phase === "idle"
    ? state.remote
      ? "Contacting Hugging Face"
      : "Reading the header"
    : (runtime.detail ?? LOAD_TEXT[runtime.phase]);
}

function saveReport(raw: unknown, name: string): void {
  const blob = new Blob([JSON.stringify(raw, null, 2) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${name.split(/[\\/]/).pop() ?? "model"}.holup.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function Scanner({ state, runtime, onFile, onUrl, onCancel, onWarm }: Props) {
  const [over, setOver] = useState(false);
  const [url, setUrl] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const errorId = useId();
  const urlId = useId();
  const busy = state.phase === "busy";

  function submit(e: FormEvent) {
    e.preventDefault();
    if (!busy) onUrl(url);
  }

  return (
    <div className="scanner" id="scan" onPointerEnter={onWarm} onFocusCapture={onWarm}>
      <label
        className={`dropzone${over ? " over" : ""}${state.phase === "error" ? " has-error" : ""}${busy ? " is-busy" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          if (!busy) onFile(e.dataTransfer.files[0]);
        }}
      >
        <input
          ref={input}
          type="file"
          disabled={busy}
          aria-describedby={state.phase === "error" ? errorId : undefined}
          onChange={(e) => {
            onFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <UploadIcon />
        <span className="dropzone-main">
          drop a <code>.gguf</code> model here to scan it
        </span>
        <span className="dropzone-aux">or press to choose a file. A holup JSON report works too.</span>
      </label>

      <form className="url-form" onSubmit={submit}>
        <label htmlFor={urlId} className="field-label">
          or scan a Hugging Face file by link
        </label>
        <div className="url-row">
          <input
            id={urlId}
            className="url-input"
            type="text"
            inputMode="url"
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            placeholder="https://huggingface.co/ORG/REPO/resolve/main/FILE.gguf"
            value={url}
            disabled={busy}
            onChange={(e) => setUrl(e.target.value)}
          />
          <button type="submit" className="button" disabled={busy || url.trim() === ""}>
            Scan link
          </button>
        </div>
      </form>

      <div className="scan-status" role="status" aria-live="polite">
        {state.phase === "idle" && (
          <p className="muted">
            Runs the real holup scanner in your browser. It reads the header only, usually a few MiB, and
            nothing is uploaded.
          </p>
        )}
        {state.phase === "busy" && (
          <div className="busy">
            <p>
              <span className="busy-name">{state.name}</span>
              <span className="muted">{busyText(state, runtime)}</span>
            </p>
            {state.step === "read" && state.read !== undefined && state.size ? (
              <progress max={state.size} value={state.read} aria-label="Bytes read" />
            ) : (
              <progress aria-label="Loading" />
            )}
            <button type="button" className="link-button" onClick={onCancel}>
              cancel
            </button>
          </div>
        )}
        {state.phase === "done" && (
          <p className="muted">
            {state.via === "report"
              ? `Showing the report ${state.name}.`
              : state.remote
                ? `Fetched ${formatBytes(state.read ?? 0)} of ${formatBytes(state.size ?? 0)} from huggingface.co. The file is not saved and nothing was uploaded.`
                : `Read ${formatBytes(state.read ?? 0)} of ${formatBytes(state.size ?? 0)}. Nothing was uploaded.`}
            {state.raw !== undefined && (
              <button type="button" className="link-button" onClick={() => saveReport(state.raw, state.name)}>
                download report (JSON)
              </button>
            )}
          </p>
        )}
      </div>
      {state.phase === "error" && (
        <p className="inline-error" id={errorId} role="alert">
          {state.message}
        </p>
      )}
    </div>
  );
}
