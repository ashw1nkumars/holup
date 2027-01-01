# Getting started

Install holup, then scan a model before you load it.

## What it does

Hol up, check that file before you load it. This tool reads a
model file without executing anything and, unless you ask for `--weights`, without loading tensor data, then reports structural
problems and suspicious chat templates in a form that works for people and for CI.

- Reader is memory-mapped, bounds-checked and capped. A malformed file produces findings, never
  a crash and never unbounded memory.
- Chat templates are parsed to a Jinja syntax tree and the tree is walked. Templates are never
  rendered or evaluated.
- Rules have stable ids, severities and a written rationale. See [rules](rules.md).
- Consistency rules (`HU301` to `HU306`) compare the header with the tensor table, adapter and
  projector rules (`HU311` to `HU319`, `HU321` to `HU325`) check LoRA and mmproj files, and tokenizer
  rules (`HU401` to `HU405`) check special-token ids, stop tokens and role markers in the
  vocabulary. Both skip quietly when a key or tensor they need is missing or the architecture
  does not fit, and both run in the default offline scan.

## Install

Python 3.12 or newer. The only runtime dependency is `jinja2`, used to parse templates.

```bash
uv tool install holup
```

or `pipx install holup`, or `pip install holup`.

To get unreleased `main`, install from git: `uv tool install git+https://github.com/ashw1nkumars/holup`.
From a checkout: `uv sync` then `uv run holup ...`.

Signature verification is an optional extra, `pip install 'holup[signing]'` (see
[Verify a signature](supply-chain.md#verify-a-signature)). Without it everything else works unchanged.

## Next steps

- [Usage](usage.md) lists every command.
- [What holup checks](checks.md) explains the findings.
- [Configuration](configuration.md) covers policy files, baselines and the ignore file.
