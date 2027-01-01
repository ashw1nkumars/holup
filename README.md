# holup

Weigh a GGUF model file before you load it.

<p align="center"><img src="docs/identity/v2/reel.svg" alt="holup identity reel" width="100%"></p>

Identity reel, also as [MP4](docs/identity/v2/reel.mp4). The first cut is kept in [docs/identity](docs/identity).

Site: <https://ashw1nkumars.github.io/holup/>

Hol up, check that file before you load it. holup reads a model file without executing anything and, unless you ask for `--weights`, without loading tensor data, then reports structural problems and suspicious chat templates in a form that works for people and for CI.

## What it does

- Reads the file safely: memory-mapped, bounds-checked and capped, so a malformed file produces findings, never a crash.
- Parses chat templates to a Jinja syntax tree and walks it. Templates are never rendered or evaluated.
- Finds hidden payloads, instructions aimed at agents, broken headers, tensor tables and tokenizers, and bad adapters and projectors.
- Scans `hf://` targets from their header bytes, before you download the model.
- Has stable rule ids with a written rationale, and reports in text, JSON, SARIF and more.

## Quick start

Python 3.12 or newer. The only runtime dependency is `jinja2`.

```bash
uv tool install holup        # or: pipx install holup, or pip install holup

holup scan models/ other.gguf                 # files and directories
holup scan hf://ORG/REPO                      # header bytes only, before you download it
holup inspect model.gguf                      # header, metadata summary, tensor types, findings
holup rules                                   # the rule catalog; `holup rules HU111` explains one
```

Exit codes: `0` clean, `1` findings at or above `--fail-on` (default `medium`), `2` usage or I/O error.

## Screenshots

| The site | A scan in the browser |
| --- | --- |
| ![holup site: a scan report with the HOL UP stamp](docs/img/site-desktop-hero.png) | ![holup site: the scanner with a result](docs/img/scanner-desktop-findings.png) |

## Documentation

- [Getting started](docs/getting-started.md): what holup does and how to install it.
- [Usage](docs/usage.md): every command, remote and store targets, report formats.
- [What holup checks](docs/checks.md): payloads, safetensors, chat-template attacks, weights, runtime advisories.
- [Provenance and supply chain](docs/supply-chain.md): template provenance, licenses, lineage, known-bad lists, signatures.
- [Other commands](docs/tools.md): diff, watch, AI-BOM and sanitize.
- [Configuration](docs/configuration.md): policy as code, baselines, suppressions, the ignore file.
- [Integrations](docs/integrations.md): the pre-load guard, Python, pre-commit and GitHub Actions.
- [Serve over HTTP](docs/serve.md): the scan service and its threat model.
- [What it does not do](docs/limitations.md): the limits of the checks.
- [Rules](docs/rules.md), [Python API](docs/api.md), [corpus results](docs/corpus.md) and the [roadmap](docs/roadmap.md).
- [Development](docs/development.md): working on holup, the browser scanner and releases.

The full index is [docs/README.md](docs/README.md).

## Status and license

holup reads the file, it does not run it. Treat a model as untrusted until you have a reason not to, and read [what it does not do](docs/limitations.md): a clean result is not a statement that a file is safe.

MIT licensed.
