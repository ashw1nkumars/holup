import { useState } from "react";
import samples from "../data/samples.json";
import type { Sample } from "../lib/report";
import { CopyButton } from "./CopyButton";
import { Report } from "./Report";

export const INSTALL = "uv tool install git+https://github.com/ashw1nkumars/holup";
const all = samples.samples as Sample[];

export function Hero() {
  const [id, setId] = useState(all[0].id);
  const sample = all.find((s) => s.id === id) ?? all[0];
  const file = sample.report.files[0];

  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-copy">
        <h1 id="hero-title">Hol up.</h1>
        <p className="hero-sentence">Check a model file before you load it.</p>
        <p className="hero-sub">
          A read-only inspector for GGUF files. It never runs the file and never loads the weights.
        </p>
        <div className="install">
          <code>
            <span className="prompt" aria-hidden>
              $
            </span>{" "}
            {INSTALL}
          </code>
          <CopyButton text={INSTALL} label="Copy the install command" />
        </div>
        <p className="hero-hint">Python 3.12 or newer. The report on the right is real scanner output.</p>
      </div>

      <div className="hero-doc">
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
        <p className="blurb" aria-live="polite">
          {sample.blurb}
        </p>
        <Report file={file} toolVersion={sample.report.version} tensors={sample.tensors} keys={sample.keys} />
      </div>
    </section>
  );
}
