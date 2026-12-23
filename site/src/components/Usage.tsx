import { CopyButton } from "./CopyButton";
import { INSTALL } from "./Hero";

const CLI = `${INSTALL}

holup scan models/ other.gguf                 # files and directories, text output
holup scan models/ --format sarif --output holup.sarif
holup scan models/ --fail-on high             # exit 1 only for high or critical findings
holup inspect model.gguf                      # header, metadata summary, tensor types, findings
holup template model.gguf --show              # chat templates and their findings, text escaped
holup rules                                   # the rule catalog; \`holup rules HU111\` explains one`;

const PRE_COMMIT = `repos:
  - repo: https://github.com/ashw1nkumars/holup
    rev: main
    hooks:
      - id: holup`;

const ACTION = `- uses: ashw1nkumars/holup@main
  with:
    paths: models
    fail-on: medium
    sarif-file: holup.sarif   # optional, for github/codeql-action/upload-sarif`;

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
        <p>Taken from the README.</p>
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
