import { useState } from "react";
import samples from "../data/samples.json";
import { useScanner } from "../hooks/useScanner";
import { type Sample, baseName } from "../lib/report";
import { CopyButton } from "./CopyButton";
import { Report } from "./Report";
import { Scanner } from "./Scanner";

export const INSTALL = "uv tool install git+https://github.com/ashw1nkumars/holup";
const all = samples.samples as Sample[];

export function Hero() {
  const [id, setId] = useState(all[0].id);
  const [index, setIndex] = useState(0);
  const scanner = useScanner();
  const { state } = scanner;
  const sample = all.find((s) => s.id === id) ?? all[0];
  const mine = state.phase === "done" ? state : null;
  const file = mine ? mine.doc.files[Math.min(index, mine.doc.files.length - 1)] : sample.report.files[0];

  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-copy">
        <h1 id="hero-title">Hol up.</h1>
        <p className="hero-sentence">Check a model file before you load it.</p>
        <p className="hero-sub">
          A read-only inspector for GGUF files. It never runs the file and never loads the weights.
        </p>

        <Scanner
          state={scanner.state}
          runtime={scanner.runtime}
          onFile={(f) => {
            setIndex(0);
            void scanner.scanFile(f);
          }}
          onUrl={(t) => {
            setIndex(0);
            void scanner.scanUrl(t);
          }}
          onCancel={scanner.cancel}
          onWarm={scanner.warm}
        />

        <p className="install-label">Or install it and scan from the command line.</p>
        <div className="install">
          <code>
            <span className="prompt" aria-hidden>
              $
            </span>{" "}
            {INSTALL}
          </code>
          <CopyButton text={INSTALL} label="Copy the install command" />
        </div>
        <p className="hero-hint">Python 3.12 or newer. The sample reports are real scanner output.</p>
      </div>

      <div className="hero-doc" aria-live="polite">
        {mine ? (
          <>
            <div className="chips" role="group" aria-label="Files in this report">
              <button type="button" className="chip" aria-pressed="false" onClick={scanner.clear}>
                back to samples
              </button>
              {mine.doc.files.length > 1 &&
                mine.doc.files.map((f, i) => (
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
            <p className="blurb">
              {mine.via === "scan"
                ? "Your file, scanned here by the same holup code the command line runs."
                : "A saved report, shown as it was written."}
            </p>
            <Report file={file} toolVersion={mine.doc.version} tensors={mine.tensors} keys={mine.keys} />
          </>
        ) : (
          <>
            <div className="chips" role="group" aria-label="Sample files">
              {all.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className="chip"
                  aria-pressed={s.id === id}
                  onClick={() => setId(s.id)}
                >
                  {s.label}
                </button>
              ))}
            </div>
            <p className="blurb">{sample.blurb}</p>
            <Report
              file={file}
              toolVersion={sample.report.version}
              tensors={sample.tensors}
              keys={sample.keys}
            />
          </>
        )}
      </div>
    </section>
  );
}
