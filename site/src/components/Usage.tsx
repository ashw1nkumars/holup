import { CopyButton } from "./CopyButton";
import { INSTALL } from "./Hero";

const CLI = `${INSTALL}

holup scan models/ other.gguf                 # files and directories, text output
holup scan models/ --format sarif --output holup.sarif
holup scan models/ --fail-on high             # exit 1 only for high or critical findings
holup inspect model.gguf                      # header, metadata summary, tensor types, findings
holup inspect model.gguf --online             # cross-check the license and base model with the model cards
holup template model.gguf --show              # chat templates and their findings, text escaped
holup scan hf://ORG/REPO                      # header bytes only, before you download it
holup scan base.gguf --lora a.gguf --mmproj p.gguf   # check an adapter and a projector against their base
holup provenance model.gguf --diff            # compare the chat template with the official one (offline)
holup diff a.gguf b.gguf                      # what changed between two files
holup carve model.gguf --output carved/       # write hidden executables or archives out, inert
holup scan model.gguf --weights               # also read the tensors: NaN or infinite values and scales, zeroed tensors
holup scan --stores                           # models in Ollama, LM Studio, HF cache, llama.cpp
holup bom model.gguf --output bom.json        # a CycloneDX ML-BOM
holup lineage hf://ORG/REPO                  # base-model chain, fine-tunes and merges, license at each step
holup verify model.gguf --against hf://ORG/REPO   # is this the file the publisher uploaded?
holup verify-signature model.gguf --public-key key.pub   # check an OpenSSF model signing signature
holup sanitize model.gguf --output clean.gguf # write a cleaned copy (local files only)
holup baseline create . --output holup-baseline.json   # then \`scan --baseline\` fails only on new findings
holup policy init --output holup.toml         # write a starter policy; \`holup policy check\` validates it
holup guard -- llama-server -m model.gguf     # scan the models a command loads, then run it
holup runtimes                                # llama.cpp and Ollama on this machine, with known GGUF parser advisories
holup watch --repo ORG/REPO --state watch.json   # what changed in a Hugging Face repo since the last run
holup serve --root models/ --token-file token       # scan over HTTP: uploads and files under --root
holup rules                                   # the rule catalog; \`holup rules HU111\` explains one`;

const PRE_COMMIT = `repos:
  - repo: https://github.com/ashw1nkumars/holup
    rev: v0.4.0
    hooks:
      - id: holup`;

const ACTION = `- uses: ashw1nkumars/holup@v0.4.0
  with:
    paths: models
    fail-on: medium
    sarif-file: holup.sarif   # optional, for github/codeql-action/upload-sarif
    policy: holup.toml        # optional, default: holup.toml or [tool.holup] if present
    baseline: holup-baseline.json   # optional, fail only on findings not in the baseline
    step-summary: true        # optional, also write a Markdown summary to the job summary`;

const blocks = [
  { id: "cli", title: "Command line", note: "Exit code 0 is clean, 1 is findings at or above --fail-on, 2 is a usage or I/O error.", code: CLI },
  { id: "pre-commit", title: "pre-commit hook", note: "Put it in .pre-commit-config.yaml.", code: PRE_COMMIT },
  { id: "action", title: "GitHub Action", note: "Optionally upload the SARIF file to code scanning.", code: ACTION },
];

export function Usage() {
  return (
    <section className="section" id="use" aria-labelledby="use-title">
      <div className="section-head">
        <h2 id="use-title">Use it</h2>
        <p>Taken from the <a href="https://github.com/ashw1nkumars/holup/blob/main/docs/usage.md">usage docs</a>.</p>
      </div>
      <div className="blocks">
        {blocks.map((b) => (
          <figure className="block" key={b.id}>
            <figcaption>
              <span className="block-title">{b.title}</span>
              <CopyButton text={b.code} label={`Copy the ${b.title} example`} />
            </figcaption>
            <pre tabIndex={0} aria-label={`${b.title} example`}>
              <code>{b.code}</code>
            </pre>
            <p className="block-note">{b.note}</p>
          </figure>
        ))}
      </div>
    </section>
  );
}
