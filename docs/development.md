# Development

Work on holup, the site, and a release.

## Set up and test

```bash
uv sync
uv run ruff check && uv run ruff format --check && uv run pytest
uv run holup rules --markdown > docs/rules.md    # after changing rules
```

The site in `site/` (Vite, React, TypeScript) scans a model in the browser and shows real scanner
output. Regenerate its sample data with `uv run python scripts/make_site_samples.py` after changing
rules; a test fails if it is stale. The scanner installs this repository's own wheel into Pyodide, so
build it first:

```bash
uv run python scripts/build_site_wheel.py     # wheel + version + hash for the site
cd site && npm ci && npm run dev
```

`npm run e2e` (after `npm run build`) scans generated files, and a model of your choice, in a real
browser and compares each report with `holup scan --format json`. It needs the cached Playwright
chromium and is not part of CI.

Tests build GGUF files at run time with a small writer in `tests/gguf_writer.py`. There are no
binary fixtures in the repository.

## Scanning in the browser

Drop a `.gguf` file, or paste a Hugging Face link, on the site. The real holup package runs in
Pyodide inside a Web Worker, so the page stays responsive. A file is read with `File.slice`, starting
with 1 MiB and growing as the parser asks for more, so a multi-gigabyte model costs a few MiB. The
bytes stay in the browser: nothing is uploaded, and the page shows how much was read. A holup JSON
report dropped on the page is recognised by its content and shown as before.

When the file has bytes no tensor claims, the page also reads up to 2 MiB of them (the start and
end of a large region) to look for hidden payloads, and counts them in the bytes read.

Limits: the page reads at most 256 MiB of a local file and 128 MiB of a remote one, and says so when
a file needs more (use the command line tool). Links work for public files on `huggingface.co` as
`/resolve/` or `/blob/` URLs or `hf://ORG/REPO/FILE.gguf`; private and gated files need
`HF_TOKEN` and the command line tool. The first scan downloads the Python runtime (about 10 MB) from
a pinned jsDelivr URL, checked with Subresource Integrity.

## Releasing

1. Bump `__version__` in `src/holup/__init__.py` and add a `CHANGELOG.md` entry.
2. Merge to `main`, then tag and push the tag:

```bash
git tag -a vX.Y.Z -m "holup X.Y.Z"
git push origin vX.Y.Z
```

The release workflow builds, checks that the tag matches the version, publishes to PyPI through
trusted publishing and creates the GitHub release.

One-time setup: a pending trusted publisher on PyPI for owner `ashw1nkumars`, repo `holup`,
workflow `release.yml`, environment `pypi`, and a `pypi` environment in the GitHub repo settings.
