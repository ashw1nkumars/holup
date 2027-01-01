# Integrations

Run holup where models are loaded and built: in front of a loader, from Python, in pre-commit and in GitHub Actions.

## Pre-load guard

A scanner only protects you if it runs when the model loads. `holup guard` wraps the command
that loads it: it finds the models on the command line, scans them with the normal pipeline
(policy, ignore file, `--fail-on`, `--online`, remote options), and then runs the command or
refuses.

```bash
holup guard -- llama-server -m ~/models/Qwen3.5-9B-Q6_K.gguf --port 8080
holup guard -- llama-cli -hf unsloth/Qwen3.5-9B-GGUF:Q6_K     # scanned before llama.cpp downloads
holup guard --dry-run -- ollama run llama3.2:1b                # show targets and decision only
alias llama-server='holup guard -- llama-server'
```

- Found: `-m/--model`, `-md/--model-draft`, `--mmproj`, `--lora`, `--lora-scaled`,
  `--control-vector`, `-mu/--model-url`, `-hf/--hf-repo ORG/REPO[:QUANT]` (with `-hff`), any other
  argument ending in `.gguf`, `ollama run|pull|create NAME`, and for `llama*` programs the
  `LLAMA_ARG_*` variables. `--target X` adds a target, `--no-discover` uses only those.
- A clean result replaces the process with the command (on Windows it runs it and passes the exit
  code on). A model that fails exits `3` and does not run the command. No model found, a model
  that could not be scanned (a network error, or an Ollama model not yet pulled) exits `2`, because
  a check that did not run is not a pass; `--allow-no-model` and `--allow-unscanned` override that,
  the latter with a loud warning.
- `-hf` is matched to the repository's files before llama.cpp fetches them, so a bad file is never
  downloaded. The scan reads headers only: it does not cover the weights, or an `mmproj` file
  llama.cpp adds on its own.

## Python API

```python
import holup

holup.require_clean("model.gguf")  # raises holup.UnsafeModelError, carrying the report
report = holup.check("hf://ORG/REPO", policy=False, fail_on="high")
print(report.ok, report.worst, [(f.file, f.rule_id) for f in report.findings])
```

`holup.check` takes the same targets and options as `scan` and returns a `Report` with `ok`,
`findings`, `files`, `errors`, `worst`, `to_json()` and `to_sarif()` (the CLI's documents). It is
typed, and importing `holup` stays cheap. See [the Python API page](api.md), including wrapping
llama-cpp-python and a registry upload hook.

## pre-commit

```yaml
repos:
  - repo: https://github.com/ashw1nkumars/holup
    rev: v0.4.0
    hooks:
      - id: holup
```

## GitHub Actions

```yaml
- uses: ashw1nkumars/holup@v0.4.0
  with:
    paths: models
    fail-on: medium
    sarif-file: holup.sarif   # optional, for github/codeql-action/upload-sarif
    policy: holup.toml        # optional, default: holup.toml or [tool.holup] if present
    baseline: holup-baseline.json   # optional, fail only on findings not in the baseline
    step-summary: true        # optional, also write a Markdown summary to the job summary
```

Leave `fail-on` unset to use the policy's `fail-on`; a value there overrides the policy.

Pin a release tag or a full commit SHA, not a branch. The hook and the action run on files you
did not write, so they should not change under you.
