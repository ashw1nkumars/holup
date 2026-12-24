# holup

Weigh a GGUF model file before you load it.

<p align="center"><img src="docs/identity/v2/reel.svg" alt="holup identity reel" width="100%"></p>

Identity reel, also as [MP4](docs/identity/v2/reel.mp4). The first cut is kept in [docs/identity](docs/identity).

Site: <https://ashw1nkumars.github.io/holup/>

![holup site: a scan report with the HOL UP stamp](docs/img/site-desktop-hero.png)

Hol up, check that file before you load it. This tool reads a
model file without executing anything and without loading tensor data, then reports structural
problems and suspicious chat templates in a form that works for people and for CI.

- Reader is memory-mapped, bounds-checked and capped. A malformed file produces findings, never
  a crash and never unbounded memory.
- Chat templates are parsed to a Jinja syntax tree and the tree is walked. Templates are never
  rendered or evaluated.
- Rules have stable ids, severities and a written rationale. See [docs/rules.md](docs/rules.md).

## Install

Python 3.12 or newer. The only runtime dependency is `jinja2`, used to parse templates.

```
uv tool install git+https://github.com/ashw1nkumars/holup
```

or from a checkout: `uv sync` then `uv run holup ...`.

## Use

```
holup scan models/ other.gguf                 # files and directories, text output
holup scan models/ --format sarif --output holup.sarif
holup scan models/ --fail-on high             # exit 1 only for high or critical findings
holup inspect model.gguf                      # header, metadata summary, tensor types, findings
holup template model.gguf --show              # chat templates and their findings, text escaped
holup rules                                   # the rule catalog; `holup rules HU111` explains one
```

Exit codes: `0` clean, `1` findings at or above `--fail-on` (default `medium`), `2` usage or I/O
error. Formats: `text`, `json`, `sarif` (SARIF 2.1.0, with a `security-severity` per rule).

Limits are configurable with `--max-string-bytes`, `--max-array-length` and `--max-array-depth`.

### Ignore file

`.holupignore` in the working directory is read automatically, or pass `--ignore-file`.

```
# ignore a rule everywhere
HU205
# ignore a rule for matching files (no slash: file name; otherwise path relative to this file)
HU111 models/experimental/*.gguf
# ignore every rule for a file
* vendor/known-odd.gguf
```

Unknown rule ids are an error, so a typo cannot quietly turn a check off.

### pre-commit

```yaml
repos:
  - repo: https://github.com/ashw1nkumars/holup
    rev: main
    hooks:
      - id: holup
```

### GitHub Actions

```yaml
- uses: ashw1nkumars/holup@main
  with:
    paths: models
    fail-on: medium
    sarif-file: holup.sarif   # optional, for github/codeql-action/upload-sarif
```

## What it does not do

- It does not look at tensor weights, so it cannot find a backdoor in the weights or tell that a
  model was trained to misbehave.
- Chat-template and metadata checks are heuristics. They can flag harmless files (false
  positives) and miss deliberate evasions, such as text assembled through variables the tool
  does not track (false negatives). A clean result is not a statement that a file is safe.
- Big-endian files are detected but not parsed. GGUF version 1 is reported, not parsed.
- No detection rates are claimed, because none were measured.

Treat the file as untrusted until you have a reason not to. holup reads it, it does not run it.

## Development

```
uv sync
uv run ruff check && uv run ruff format --check && uv run pytest
uv run holup rules --markdown > docs/rules.md    # after changing rules
```

The site in `site/` (Vite, React, TypeScript) shows real scanner output. Regenerate its data with
`uv run python scripts/make_site_samples.py` after changing rules; a test fails if it is stale.
Then `cd site && npm ci && npm run dev`.

Tests build GGUF files at run time with a small writer in `tests/gguf_writer.py`. There are no
binary fixtures in the repository.
