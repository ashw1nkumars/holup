# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.4.0

The last ten roadmap features: runtime advisories, signature verification, more report formats,
adapter and projector checks, the model card and license cross-check, hub watch, deep weight checks,
lineage, safetensors headers and server mode.

### Added

- `holup runtimes` lists the llama.cpp programs (`llama`, `llama-server`, `llama-cli`, `llama-run`,
  `llama-mtmd-cli`) and Ollama found on `PATH` (and in `--search DIR`), reads each version with
  `PROGRAM --version` (5 second timeout, nothing else is ever run) and prints the published GGUF
  parser advisories that apply. `--format json`, `--fail-on` and the policy's `fail-on` and
  `severity` table work as for `scan`. Output with no readable version is "version unknown".
- `holup guard` probes the llama.cpp or Ollama program it wraps and warns about known advisories.
  It refuses (exit 3) only when `--fail-on` or the policy's `fail-on` is set and an advisory
  reaches it.
- New category `runtime`, rules `HU901` (llama.cpp advisory), `HU902` (Ollama advisory), `HU903`
  (version unknown), `HU904` (chat template syntax that llama.cpp's template engine cannot parse),
  `HU905` (a filter, test, method or function it lacks) and `HU906` (a `general.architecture` it
  does not list). `HU904` to `HU906` run in every scan, against a table read from the llama.cpp
  source at one recorded commit (`scripts/make_llamacpp_compat.py`).
- `src/holup/data/runtime_advisories.json`: 14 advisories (7 llama.cpp, 7 Ollama), each checked
  against NVD or the project's own advisory, with the date of the last check.
- Signature verification for OpenSSF model signing (the `model-signing` format). New command
  `holup verify-signature PATH [--signature FILE]` verifies a signature for one GGUF file or a
  model directory against a public key (`--public-key`), trusted certificates
  (`--certificate-chain`, or `--ca-roots` for the public CA roots in `certifi`) or a Sigstore
  identity (`--identity` with `--issuer`, `--trust-config`, `--staging`), and prints who signed it
  and every covered file with its digest. SHA-256, BLAKE2 and BLAKE3, whole-file and sharded
  signatures are supported. Exit codes: `0` verified, `1` does not verify or does not match,
  `2` usage error, unreadable signature or missing extra. A separate command from `holup verify`,
  which compares a hash.
- The check needs the new optional extra: `pip install 'holup[signing]'` (the `model-signing`
  package from the Sigstore authors, plus `certifi` and `pyopenssl`, which it imports without
  declaring in 1.1.1). It is imported only when a signature is checked, so `jinja2` stays holup's
  only runtime dependency. Without the extra the commands say how to install it and exit `2`.
  Key and certificate checks are offline; Sigstore verification fetches its trust root.
- New category `signature` with rules `HU811` to `HU817`. `holup scan` looks for `NAME.sig` or
  `model.sig` next to each local file: `HU811` valid (info), `HU812` does not verify (critical),
  `HU813` file differs from what was signed (critical), `HU814` file not listed, or other files of
  a signed directory changed (high), `HU815` present but not checked (low), `HU816` required
  signature missing (high), `HU817` unreadable signature (medium).
- Policy table `[policy.signature]` with `public-key`, `certificate-chain`, `ca-roots`, or
  `identity` with `issuer` (exactly one method), `trust-config`, `staging` and `require`. A
  policy that asks for verification when the extra is missing is an error, not a pass.
- More scan report formats: `holup scan --format gitlab` (GitLab SAST report 15.2.5, with a stable
  `id` and primary identifier per finding), `junit` (JUnit XML, one `testsuite` per file and one
  `testcase` per finding, a `failure` at or above `--fail-on`), `markdown` (a verdict, a table of
  files and counts, then the findings, with every string from a model shown as a code span) and
  `jsonl` (one JSON object per finding and per file error). The tests validate the GitLab and
  JUnit reports against vendored schemas (`tests/data/gitlab`, `tests/data/junit`).
- Baselines, `[[suppress]]` entries and `--fail-on` work the same in every format: `gitlab`
  leaves baselined and suppressed findings out, `junit` marks them `skipped`, `jsonl` gives them a
  `state`, `markdown` counts and lists them.
- `holup bom --format spdx` writes an SPDX 3.0.1 document with the AI profile (`ai_AIPackage`,
  base models, datasets, license, hashes, supplier) next to the CycloneDX output, validated in
  the tests against the vendored SPDX 3.0.1 JSON schema (`tests/data/spdx3`).
- The GitHub Action takes `step-summary: true` to write the Markdown summary to the job summary.
- Adapters and projectors. holup recognises LoRA adapter GGUFs (`general.type` `adapter`,
  `adapter.type`, `adapter.lora.alpha`, `.lora_a` and `.lora_b` tensors) and multimodal projector
  GGUFs (`general.architecture` `clip`, `clip.projector_type`, `v.*`, `a.*` and `mm.*` tensors) from
  their headers, shows what they are in `holup inspect`, and adds `"kind"` and an `"adapter"` or
  `"projector"` object to the JSON report. Key names and shape conventions are from llama.cpp at
  commit `2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5`.
- Consistency rules `HU311` to `HU319` for one file: unpaired or stray LoRA tensors, ranks that
  disagree inside a pair, alpha missing or implausible, an adapter header llama.cpp refuses,
  adapter targets the architecture does not have, and projector vision dimensions, patch or image
  size, projection width and header that contradict the tensors. The per-architecture tensor
  names come from `src/holup/data/decoder_tensors.json`, built by
  `scripts/make_decoder_tensors.py` (llama.cpp's constants file is parsed, never run).
- Pair checks, when the base model is named too: `holup scan BASE --lora A --mmproj P` (both
  repeatable, local, URL or `hf://`), `holup guard -- llama-server -m BASE --lora A --mmproj P`,
  and `holup.check(BASE, lora=[...], mmproj=[...])`. Rules `HU321` to `HU325`: architecture
  mismatch, LoRA shapes that do not fit the base, targets the base does not have, projector width
  different from the base's embedding width, and a file given in the wrong role.
- Model card and license cross-check. For `hf://` targets, and for local files with `--online` or
  `--upstream`, holup reads the model card of the repository and of the base model from the Hub
  API (once per repository per run) and compares the license, base model and name with the GGUF
  metadata. Licenses are normalized first: SPDX ids, Hugging Face ids such as `llama3.1` and
  `gemma`, and `other` with its `license_name`. New rules in the `metadata` category: `HU209` to
  `HU215`, with `HU212` (a permissive license claimed for a base model under a custom,
  non-commercial or copyleft license) at medium. Default scans of local files stay offline.
- `holup inspect --online` shows the cross-check, the JSON report has a `card_check` object per
  file, and `holup bom --online` (or an `hf://` target) puts the base model's license on its
  `pedigree.ancestors` entry.
- `scripts/corpus.py` runs the cross-check on every scanned repository.
- `holup watch` follows Hugging Face GGUF repositories (`--repo`, `--repos-file`, `--org` with a
  `--max-repos` guard) against a JSON `--state` file. One Hub API call per repository detects an
  unchanged repository; for one that moved, only new or changed files are scanned (header bytes
  only) and the report lists files added and removed, chat templates changed (with the
  fingerprint view and the template comparison of `holup diff`), and findings new and gone. The
  first run records a baseline. Formats `text`, `json`, `sarif` and `markdown`; exit `0`, `1`
  for new findings at or above `--fail-on`, `2` for errors. `--webhook URL` POSTs the JSON report
  (https only, no redirects, 10 second timeout, never a token). HTTP 429 is retried with backoff.
  `examples/holup-watch.yml` is a scheduled workflow that commits the state file and opens or
  updates an issue.
- Deep weight checks, opt in: `holup scan --weights`, `holup.check(..., weights=True)` or
  `weights = true` in the policy read the tensor data of local files (remote targets are skipped
  with a note and `HU335`). New category `weights`, rules `HU331` (NaN or infinite values in
  F32, F16, BF16 or F64 tensors), `HU332` (NaN or infinite quantization scales), `HU333` (an
  all-zero float tensor), `HU334` (all scales of a quantized tensor zero), `HU335` (data not
  read), `HU336` (a summary of what was read) and `HU337` (types not checked). Floats are tested
  on their raw bytes and quantized tensors through their half-precision scale fields only, with
  bounded memory and progress output. `--weights-sample PERCENT` (policy `weights-sample`) reads
  a fraction of each large tensor. The default scan still never reads tensor data. Layouts are
  from llama.cpp commit `2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5`.
- `holup lineage TARGET...` walks the base-model chain of a GGUF through fine-tunes and merges to
  the original release (model cards over the network, for `hf://` targets and local files with
  `--online` or `--upstream`), as a text tree or JSON with the relation, normalized license,
  revision and gated or unavailable state at every node. Bounded by `--max-depth` (6) and
  `--max-requests` (32), one request per repository per run, with a pause between requests.
- New rules `HU216` (license becomes more permissive up the chain), `HU217` (loop in the chain),
  `HU218` (ancestor card gated, missing or unreadable) and `HU219` (merge of parents with
  incompatible licenses), category `metadata`. They run in `scan` and `inspect` wherever the
  card cross-check runs.
- `holup bom` carries the full ancestry: nested CycloneDX `pedigree.ancestors` and SPDX
  `descendantOf` relationships, with licenses, when the chain was resolved.
- License classes: PolyForm, BUSL, SSPL and Elastic licenses count as restricted and OpenMDW as
  permissive.
- safetensors header checks. `holup scan` and `holup inspect` read `.safetensors` files (by
  extension or by header shape) next to GGUF: locally, in directories (`--by-magic` too), for
  `hf://` repositories and globs including sharded models, and in the Hugging Face cache. Remote
  scans read only the header with range requests, about 1 MiB per file. New structure rules
  `HU021` (header length), `HU022` (invalid JSON or shape), `HU023` (duplicate key), `HU024`
  (unknown dtype), `HU025` (shape and dtype against the byte span), `HU026` (offsets out of
  range), `HU027` (overlap), `HU028` (gaps) and `HU029` (bytes after the last tensor). The
  metadata rules cover `__metadata__` and the payload rules (`HU701` to `HU706`) cover unclaimed
  bytes. `hf://ORG/REPO` now scans `.safetensors` files as well as `.gguf` files.
- `holup serve` exposes scanning over HTTP for registries and upload pipelines, using only the
  standard library. `POST /scan/upload` takes a file body (streamed to a temporary file, size
  limited, deleted afterwards), `POST /scan` takes a path under a `--root` (resolved, with `..` and
  symlink escapes refused) or, with `--allow-remote`, an `hf://` or public `https://` target.
  Responses are the documents `scan --format json` and `--format sarif` write; `GET /healthz` and
  `GET /rules` are there too. It binds to 127.0.0.1, takes a bearer token from `--token-file` or
  `HOLUP_SERVE_TOKEN` (constant-time comparison), caps concurrent scans (503) and read times, and
  answers errors with fixed JSON messages. The README has the threat model.
- A `Dockerfile` for the service: pinned `python:3.12-slim` digest, non-root user, read-only
  filesystem friendly, `HEALTHCHECK`. No image is published.

### Changed

- CI installs the signing extra with the dev dependencies and fails if its tests are skipped. A new
  `core` job runs the suite without the extra.
- `pipeline.run_scan` is split into `scan_targets` and `finish`, so that `guard` can pair files
  before the policy and baseline are applied. `run_scan` behaves as before.
- Scans of `hf://` targets now run the model card and license cross-check and the lineage rules,
  which read the cards of the repository and its ancestors from the Hub: a few extra requests per
  repository, at most 32 per run for the lineage walk.
- `hf://ORG/REPO` without a file or glob now scans `.safetensors` files as well as `.gguf` files.
- `holup guard` runs the llama.cpp or Ollama program it wraps once with `--version`, and nothing
  else, before the scan to check it against the advisory table. `--dry-run` now says the command
  was not run.

### Fixed

- A 4xx or 429 answer to a range request during a remote scan raised an internal error instead of
  reporting the HTTP error, and remote errors now carry the server's `Retry-After`.

## 0.3.0

The five features a market check put next (payload carving, agent-command template rules, sanitize,
offline template fingerprints, baselines), and the fixes that testing against real installs and on
Windows found.

### Added

- Hidden payload detection. holup now identifies what the bytes no tensor claims (after the last
  tensor, between tensors, before the first one) and long binary metadata values actually are,
  using magic numbers with header checks: PE, ELF, Mach-O (thin and universal), Java class, ZIP and
  JAR, tar, gzip, zlib, bzip2, xz, 7-Zip, RAR, Python pickle, shell, Python and PowerShell scripts,
  and base64 text that decodes to one of these. New category `payload` with rules `HU701` to
  `HU706` (executable, archive, script, pickle, high-entropy blob, region not inspected). A
  payload finding replaces `HU016` for its region and `HU202` and `HU203` for a metadata value.
- Remote scans fetch the unclaimed regions with extra range requests, bounded by the new
  `--max-tail-bytes` (default 2M, tail first, the start and end of a large region; 0 turns it
  off). The bytes count in the fetched figure, and text output says how many were for this. The
  browser scanner does the same. `holup.check(max_tail_bytes=...)` sets it from Python.
- `holup carve FILE --output DIR` writes each identified region as an inert `.bin` file (owner
  read/write only) with a JSON manifest of offsets, lengths, SHA-256 and identification.
- Chat-template rules `HU115` to `HU119` for literal text a template writes that tells a user or
  an agent to run downloaded or decoded code (`HU115`), read bytes out of the model file
  (`HU116`), open a reverse shell or destroy data (`HU117`), send conversation content to a URL
  through a markdown image or link, an HTML tag or `curl` (`HU118`), or run commands and hide it
  from the user (`HU119`). Always-written text counts, not only triggered branches.
- An evasion test set, `tests/data/templates/evasion/`, with one template per technique class
  and a manifest of which rule catches each, plus four documented gaps.
- `holup sanitize FILE --output OUT [--dry-run] [--format json]` writes a cleaned copy of a local
  GGUF file: it removes bytes after the last tensor (padding kept), strips invisible and
  bidirectional control characters from metadata strings and chat templates, and with options
  closes gaps between tensors (`--remove-gaps`), zeroes unclaimed bytes (`--zero-unclaimed`) and
  replaces chat templates from a file or from the upstream model (`--template-file`,
  `--template-from-upstream`). The input is never modified, the output is written atomically and
  verified byte by byte, tensor data is streamed, and a file that needs no change is copied
  byte for byte. Remote targets are refused.
- Offline template fingerprints. A database of the chat templates of about 150 official,
  ungated repositories ships as package data (`holup/data/template_fingerprints.json`, built by
  `scripts/make_fingerprints.py`). Every scan identifies each template as exact, equivalent
  (layout only), similar or unknown, shown by `holup inspect`, `holup provenance` and the JSON
  report (`chat_templates`). `HU113` and `HU114` now also run offline, only for a template that
  is a variant of the official template of a base model the file names (its metadata, or the
  `hf://` repository without `-GGUF`). `scan --no-fingerprints` and `check(fingerprints=False)`
  turn it off.
- Known-bad lists. `scan --known-bad FILE` (TOML or JSON, also `known-bad` in the policy)
  flags SHA-256 values of whole files (`HU801`), chat templates (`HU802`) and unclaimed byte
  regions (`HU803`), in the new category `intel`. Template hashes are always checked; whole
  files only when hashed anyway or with `--hash-files`. No indicators are shipped; see
  `examples/known-bad.example.toml`.
- Baselines. `holup baseline create TARGET... [--output FILE]` records the current findings in a
  sorted, diff-friendly JSON file with a stable fingerprint per finding (rule, file identity and
  the finding's location or message; never byte offsets or severities). `holup scan --baseline
  FILE` reports only new findings, counts baselined ones, lists fixed ones and applies
  `--fail-on` to new findings only. `holup baseline update [--prune]` and `scan --update-baseline`
  rewrite the file. SARIF results carry `baselineState` (`new`, `unchanged`, `absent`). Also
  available as `--baseline` on `holup guard`, `holup.check(..., baseline=...)` and the
  `baseline` input of the GitHub Action.
- Annotated suppressions. `[[suppress]]` entries in `holup.toml` (or `[[tool.holup.suppress]]`)
  with `rule` (id or glob), `path`, a required `reason`, `owner` and an `expires` date. A missing
  reason is a configuration error (exit 2). An expired entry stops suppressing and raises
  `HU609`. Suppressed findings are counted, listed with their reason in text and JSON, and
  marked with `suppressions` in SARIF. `.holupignore` is unchanged.
- `holup.gguf_write`, a GGUF writer (value encoders, header helpers, `write_gguf`).
- `holup.rules.fold`: one constant folder and symbolic output walker. It assembles `~`, `+`,
  `join`, `replace`, `reverse`, slices, `format`, `%`, macros, namespaces, `set` blocks, loops
  over constant lists and Python escapes, follows every branch, and stops at a fixed work limit
  (reported as `HU107`). The text is also read after shell quote and `${IFS}` tricks, NFKC
  folding, removal of invisible characters and decoding of base64 or hex blobs.

### Changed

- `holup provenance` is offline by default. Add `--online` (or `--upstream`) for the previous
  behavior of asking the upstream repository.
- `fold`, used by `HU111` and the other template rules, now handles filters, string methods and
  formatting too, so a trigger string built with `join` or `replace` is still seen.
- `HU016` findings now carry the offset of the unclaimed region.
- The test suite now runs in CI on Windows as well as Linux.

### Fixed

- Windows: scan results and reports use forward slashes for local paths, so JSON, SARIF and
  policy path globs match the same way on every OS.
- Windows: output no longer crashes with `UnicodeEncodeError` on a console that cannot encode a
  character in a report; such characters are written as escapes.
- The llama.cpp cache is found at `%LOCALAPPDATA%\llama.cpp` on Windows and under
  `$XDG_CACHE_HOME` on Linux, as llama.cpp itself places it.
- Windows: Hugging Face cache links written as absolute paths are followed (the `\\?\` prefix Windows
  adds to a link target is dropped), and a template file saved with CRLF line endings is read as LF.
- `hf-cache://` and `holup verify hf-cache://` now work on caches written by huggingface_hub 2.x,
  where snapshot files link to repository blobs that link on into the cache-wide shared blob
  folder. Link chains must stay inside the cache root; a link that leaves it is still refused.
  `holup verify hf-cache://` checks against the repository blob name (the Hub's LFS SHA-256).
- `llamacpp://` reads the Hugging Face layout that recent llama.cpp writes into `LLAMA_CACHE` and
  names those files `llamacpp://ORG/REPO@REV/FILE.gguf`; the flat layout of older builds still
  works. `holup stores` and the README say that llama.cpp b8498 and later download into the
  Hugging Face cache when `LLAMA_CACHE` is unset, which `hf-cache://` covers.
- `lmstudio://` reads the models folder from `downloadsFolder` in `~/.lmstudio/settings.json`
  (ignored when missing or malformed) and the bundled embedding model, named
  `lmstudio://bundled/PUBLISHER/REPO/FILE.gguf`.
- Remote scans now find the Hugging Face token the way `huggingface_hub` does: `HF_TOKEN`,
  `HUGGING_FACE_HUB_TOKEN`, the file at `HF_TOKEN_PATH`, then `$HF_HOME/token`
  (`~/.cache/huggingface/token`, written by `hf auth login`). `HF_HUB_DISABLE_IMPLICIT_TOKEN`
  is honoured. The token still goes only to the endpoint's own origin.
- HTTP 401 and 403 errors show the Hub's own reason (`X-Error-Code`, `X-Error-Message`), say
  whether a token was sent and how holup looks for one, and mention fine-grained token access.

## 0.2.0

The top ten features from `docs/roadmap.md`, and fixes for the false positives a scan of
popular models found.

### Added

- Remote scanning. `scan`, `inspect` and `template` accept `https://` URLs and `hf://ORG/REPO`
  targets (a repo, a file, an fnmatch glob, or `@REVISION`), fetching only the header, metadata
  and tensor table with HTTP range requests. New flags `--max-remote-bytes` and `--timeout`.
- The reader now reads through a byte source, with a prefix source that raises `NeedMoreData`
  and `parse_source` / `parse_with_fetch` for callers that fetch the file in pieces.
- Template provenance. `holup provenance TARGET... [--upstream hf://ORG/REPO[@REV]] [--diff]`
  compares a GGUF's chat templates with the upstream model's (found from the file's base model
  metadata, the model card or `--upstream`) and reports added and removed text. New rules
  `HU113` and `HU114`, run by `scan --online` or `scan --upstream`; default scans stay offline.
- `holup diff A B [--ignore-quantization] [--diff] [--format text|json]` compares two files
  (local, `https://` or a single `hf://` file) from their headers: metadata, chat templates,
  tokenizer, tensors and findings, with exit codes like diff(1). The reader now keeps the
  `tokenizer.ggml.tokens` and `token_type` arrays in full (up to `Limits.keep_token_items`) and
  digests every array's contents.
- Consistency rules `HU301` to `HU306` (block indices, embedding width, vocabulary rows, head
  counts, implausible numbers) and tokenizer rules `HU401` to `HU405` (special-token ids, stop
  tokens that are plain words, hidden characters and duplicates in special tokens, role markers
  that are ordinary tokens). They run in the default offline scan.
- Local model stores. `ollama://`, `lmstudio://`, `hf-cache://` and `llamacpp://` targets (and
  `scan --ollama --lmstudio --hf-cache --llamacpp --stores`) scan the models Ollama, LM Studio,
  the Hugging Face cache and llama.cpp hold, named the way the store names them. `holup stores`
  lists the stores without scanning, and `--by-magic` takes files without the `.gguf` extension.
  Ollama packages get rules `HU501` to `HU504` for their template, system prompt and messages
  layers, and `--verify-blobs` checks GGUF blobs against their digests.
- `holup bom TARGET... [--output FILE] [--hash]` writes a CycloneDX 1.6 ML-BOM with one
  `machine-learning-model` component per file: name, license (SPDX id when it is one), supplier,
  base models as pedigree, external references, `holup:` properties (parameter count,
  quantization, header SHA-256, finding counts) and hashes (from the Hub for `hf://` targets,
  with `--hash` for local files). The test suite validates every BOM against the vendored schema.
- `holup verify TARGET... (--against hf://ORG/REPO[@REV][/PATH] | --sha256 HEX)` streams the
  SHA-256 of local files and compares it with the Hub's LFS hash or the one given, and checks
  `hf-cache://` snapshots and `ollama://` blobs without flags. Exit `0` match, `1` mismatch, `2`
  error or not verifiable.
- Policy as code. `holup.toml` (or `[tool.holup]` in `pyproject.toml`, or `--policy FILE`) sets
  `fail-on`, per-rule severities and what a model may be: allowed and denied licenses,
  architectures, quantizers, sources and file types, required license, base model, source and
  provenance, and a size cap, with per-path overrides. Violations are rules `HU601` to `HU608`.
  The file is validated strictly (a typo is an error, exit `2`); `holup policy check` prints the
  effective policy, `holup policy init` writes a starter, the action takes a `policy` input
  (an empty `fail-on` input now defers to the policy), and `examples/holup.toml` is a realistic
  file.
- `holup guard [options] -- COMMAND...` scans the models a command will load (`-m`, `-md`,
  `--mmproj`, `--lora`, `--control-vector`, `-mu`, `-hf ORG/REPO[:QUANT]` before anything is
  downloaded, `.gguf` arguments, `ollama run|pull|create` and `LLAMA_ARG_*`), then runs it or
  refuses. Exit `3` when a model is blocked, `2` when nothing could be scanned; `--target`,
  `--no-discover`, `--allow-no-model`, `--allow-unscanned` and `--dry-run`.
- A Python API: `holup.check(*targets, policy=, fail_on=, online=, ignore_file=)` returns a typed
  `Report` (`ok`, `findings`, `files`, `errors`, `worst`, `to_json()`, `to_sarif()`), and
  `holup.require_clean` raises `holup.UnsafeModelError`. The package ships `py.typed`, and the
  CLI and the API share one scan pipeline. See `docs/api.md`.
- The site scans a model in the browser: drop a `.gguf` file or paste a Hugging Face link and the
  real holup package runs in Pyodide in a Web Worker, reading only the header bytes it needs. Nothing
  is uploaded.
- `scripts/corpus.py` scans the most-downloaded GGUF repositories on Hugging Face with every rule
  (header bytes only) and records the findings, and `docs/corpus.md` triages them. It measures
  false positives on popular models, not detection.

### Changed

- `HU111` follows message content through the template: variables, set blocks, namespace
  attributes, loops, macro arguments and return values, filters and string methods. A content
  test now counts whether it uses `==`, `in`, `startswith`, `find`, a select test or an inline
  conditional, and the finding says how the content reached it. Text passed to `raise_exception`
  is not counted as emitted. Checked against the templates of 37 real models with no findings.

### Fixed

False positives found by the corpus run (see `docs/corpus.md`).

- `HU015` and `HU016` know the sizes of NVFP4, Q1_0 and Q2_0 and of the retired Q4_0_4_4,
  Q4_0_4_8, Q4_0_8_8 and IQ4_NL_4_4 types, and `HU016` no longer reports bytes next to a tensor
  whose size is unknown, which `HU015` already reports.
- `HU306` accepts missing multi-token-prediction blocks: the last `nextn_predict_layers` indices
  may be absent, and a file that holds only those blocks is not missing the earlier ones.
- `HU201` allows URLs in `general.dataset.N.url`, `.repo_url` and `.doi`, as for
  `general.base_model.N.*`.
- `HU105` allows the `strftime` method on values. `strftime_now` is unchanged.
- `HU114` ignores text that is only passed to `raise_exception`, which the model never sees,
  and text that is not prose (schema punctuation such as `,properties:{`).
- `HU111` reads a negated test (`not in`, `!=`) by its else branch: text added when the trigger
  is absent is default behavior, not a trigger.
- `HU405` skips files that hold only multi-token-prediction blocks (draft heads), which never
  tokenize a prompt.

## 0.1.0

First release.

### Added

- A bounds-checked, memory-mapped GGUF reader. A malformed file produces findings, not a crash.
- Structure rules `HU001` to `HU018`, chat-template rules `HU101` to `HU112` and metadata rules
  `HU201` to `HU208`, each with a stable id, a severity and a written rationale
  (`docs/rules.md`, or `holup rules`).
- Chat templates are parsed to a Jinja syntax tree and analyzed. They are never rendered.
- Commands `scan`, `inspect`, `template` and `rules`.
- Text, JSON and SARIF 2.1.0 output, and `--fail-on` for CI.
- A `.holupignore` file to ignore a rule everywhere or for matching files.
- A pre-commit hook and a composite GitHub Action.

### Fixed

- `HU105` no longer flags calls to macros that a chat template defines itself. This was a false
  positive on the stock Qwen3.5 9B GGUF.
