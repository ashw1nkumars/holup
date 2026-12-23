import { useId, useRef, useState } from "react";
import { MAX_REPORT_BYTES, type ScanDocument, baseName, parseReport } from "../lib/report";
import { Report } from "./Report";
import { UploadIcon } from "./Icons";

type State =
  | { kind: "idle" }
  | { kind: "reading"; name: string }
  | { kind: "error"; message: string }
  | { kind: "loaded"; name: string; doc: ScanDocument };

export function DropZone() {
  const [state, setState] = useState<State>({ kind: "idle" });
  const [over, setOver] = useState(false);
  const [index, setIndex] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const errorId = useId();

  async function load(file: File | undefined) {
    if (!file) return;
    if (file.size > MAX_REPORT_BYTES) {
      setState({ kind: "error", message: "That file is over 8 MiB, too large for a scan report." });
      return;
    }
    setState({ kind: "reading", name: file.name });
    let text: string;
    try {
      text = await file.text();
    } catch {
      setState({ kind: "error", message: "The browser could not read that file." });
      return;
    }
    const result = parseReport(text);
    if (!result.ok) {
      setState({ kind: "error", message: result.error });
      return;
    }
    setIndex(0);
    setState({ kind: "loaded", name: file.name, doc: result.doc });
  }

  const clear = () => {
    setState({ kind: "idle" });
    if (input.current) input.current.value = "";
  };

  const file = state.kind === "loaded" ? state.doc.files[Math.min(index, state.doc.files.length - 1)] : null;

  return (
    <section className="section drop" id="your-report" aria-labelledby="drop-title">
      <div className="section-head">
        <h2 id="drop-title">Your own report</h2>
        <p>
          Read in this browser only. Nothing is uploaded and nothing leaves the page.
        </p>
      </div>

      <label
        className={`dropzone${over ? " over" : ""}${state.kind === "error" ? " has-error" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          void load(e.dataTransfer.files[0]);
        }}
      >
        <input
          ref={input}
          type="file"
          accept=".json,application/json"
          aria-describedby={state.kind === "error" ? errorId : undefined}
          onChange={(e) => void load(e.target.files?.[0])}
        />
        <UploadIcon />
        <span className="dropzone-main">
          drop the output of <code>holup scan --format json</code> here
        </span>
        <span className="dropzone-aux">
          {state.kind === "reading" ? `reading ${state.name}` : "or press to choose a file"}
        </span>
      </label>

      <div className="drop-status" aria-live="polite">
        {state.kind === "error" && (
          <p className="inline-error" id={errorId} role="alert">
            {state.message} Try the output of <code>holup scan model.gguf --format json</code>.
          </p>
        )}
        {state.kind === "idle" && <p className="muted">No report loaded yet.</p>}
        {state.kind === "loaded" && (
          <p className="muted">
            Showing {state.name}
            <button type="button" className="link-button" onClick={clear}>
              clear
            </button>
          </p>
        )}
      </div>

      {state.kind === "loaded" && file && (
        <div className="drop-doc">
          {state.doc.files.length > 1 && (
            <div className="chips" role="group" aria-label="Files in this report">
              {state.doc.files.map((f, i) => (
                <button
                  key={`${f.path}-${i}`}
                  type="button"
                  className="chip"
                  aria-pressed={i === index}
                  onClick={() => setIndex(i)}
                >
                  {baseName(f.path)}
                </button>
              ))}
            </div>
          )}
          <Report file={file} toolVersion={state.doc.version} tensors={null} keys={null} />
        </div>
      )}
    </section>
  );
}
