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
uv tool install holup
```

or `pipx install holup`, or `pip install holup`.

To get unreleased `main`, install from git: `uv tool install git+https://github.com/ashw1nkumars/holup`.
From a checkout: `uv sync` then `uv run holup ...`.

## Use

```
holup scan models/ other.gguf                 # files and directories, text output
holup scan models/ --format sarif --output holup.sarif
holup scan models/ --fail-on high             # exit 1 only for high or critical findings
holup inspect model.gguf                      # header, metadata summary, tensor types, findings
holup template model.gguf --show              # chat templates and their findings, text escaped
holup provenance model.gguf --diff            # compare the chat template with the upstream model's
holup rules                                   # the rule catalog; `holup rules HU111` explains one
```

Exit codes: `0` clean, `1` findings at or above `--fail-on` (default `medium`), `2` usage or I/O
error. Formats: `text`, `json`, `sarif` (SARIF 2.1.0, with a `security-severity` per rule).

Limits are configurable with `--max-string-bytes`, `--max-array-length` and `--max-array-depth`.

### Scan before you download

`scan`, `inspect` and `template` also take remote targets, mixed freely with local paths:

```
holup scan https://example.com/models/model.gguf
holup scan hf://ORG/REPO                          # every .gguf file in the repo
holup scan hf://ORG/REPO/model-Q4_K_M.gguf        # one file
holup scan 'hf://ORG/REPO/*Q4_K_M*.gguf'          # a glob (fnmatch) over the repo's file paths
holup scan hf://ORG/REPO@v1.0/model.gguf          # a branch, tag or commit (default: main)
```

holup asks the server for byte ranges, starting with the first 1 MiB and growing as the parser
needs more. The parser stops at the end of the tensor table, so a 7.5 GB model costs about 16 MB
of traffic, and text output says how much was fetched. `--max-remote-bytes` caps that per file
(default 128M). Hitting the cap, a network error or a file that changes mid-scan exits with `2`
and an error for that target. It is never reported as a finding.

- Plain `http://` is refused except for localhost. Redirects (Hugging Face sends files to a CDN)
  are followed up to five times, and `--timeout` sets the per-request timeout (default 30 s).
- `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) is sent as a bearer token only to the Hugging Face
  host, `HF_ENDPOINT` if set, and is dropped on a redirect to any other host. It is never printed.
- Reports name the target without its query string, so signed links are not printed.
- It still reads no tensor data. A clean remote scan says nothing about the weights, and the
  bytes you scanned are not pinned: download the file later and it could differ, so scan what you
  actually load.

### Template provenance

A re-quantizer can change a model's chat template, and poisoned templates in GGUF files are a
known way to backdoor a model. `holup provenance TARGET...` asks a sharper question than the
template rules: is this the template the model it claims to come from ships with, and if not,
what text did the GGUF add?

```
holup provenance model.gguf
holup provenance hf://ORG/REPO/model-Q4_K_M.gguf --diff
holup provenance model.gguf --upstream hf://ORG/REPO@REV --format json
holup scan models/ --online                   # adds HU113 and HU114 to the scan
```

- The upstream is `--upstream` if given (used alone). Otherwise it comes from the file's
  `general.base_model.N.repo_url` entries (only model URLs on the Hugging Face host), then from
  the `base_model` field of the model card for `hf://` targets. If there are several, the
  template matches if it matches any of them.
- The upstream's template is read from `chat_template.jinja`, `chat_template.json` or
  `tokenizer_config.json` (first one that has one), and named templates also from
  `additional_chat_templates/NAME.jinja`. Templates are paired by name. Each pair is `identical`,
  `equivalent` (only line endings, trailing whitespace or outer blank lines differ) or
  `different`, with the added, removed and edited text (prose only: single identifier-like
  strings such as dictionary keys are ignored, and a string that changed a little is listed as
  edited, not added), findings only the GGUF template has, and with `--diff` a unified diff.
  A template that only the GGUF has, when the upstream ships others, counts as different. Everything is parsed, nothing is rendered.
- `HU113` (low): the template differs from the upstream's. `HU114` (medium): it adds text the
  upstream template does not have. They run only with `scan --online` or `--upstream`; a default
  scan stays offline. An upstream that cannot be fetched (gated, private, missing) is a note on
  stderr, never a finding or an exit code. Network rules are those of remote scanning above.
- Exit codes of `provenance`: `0` every template matches some upstream, `1` a template differs
  or has no upstream counterpart, `2` nothing to compare against, or an error.

A match means the template is the upstream's, not that the upstream is safe. A difference is a
prompt for review, not proof of tampering: re-quantizers do fix template bugs.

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
    rev: v0.1.0
    hooks:
      - id: holup
```

### GitHub Actions

```yaml
- uses: ashw1nkumars/holup@v0.1.0
  with:
    paths: models
    fail-on: medium
    sarif-file: holup.sarif   # optional, for github/codeql-action/upload-sarif
```

Pin a release tag or a full commit SHA, not a branch. The hook and the action run on files you
did not write, so they should not change under you.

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

### Releasing

1. Bump `__version__` in `src/holup/__init__.py` and add a `CHANGELOG.md` entry.
2. Merge to `main`, then tag and push the tag:

```
git tag -a vX.Y.Z -m "holup X.Y.Z"
git push origin vX.Y.Z
```

The release workflow builds, checks that the tag matches the version, publishes to PyPI through
trusted publishing and creates the GitHub release.

One-time setup: a pending trusted publisher on PyPI for owner `ashw1nkumars`, repo `holup`,
workflow `release.yml`, environment `pypi`, and a `pypi` environment in the GitHub repo settings.

Tests build GGUF files at run time with a small writer in `tests/gguf_writer.py`. There are no
binary fixtures in the repository.
