# Other commands

Compare files, watch repositories, write an inventory, and write a cleaned copy.

## Compare two files

`holup diff A B` answers "what did this re-upload change?" from the headers alone, so with remote
targets neither file is downloaded. A and B are each one file: a local path, an `https://` URL or
an `hf://ORG/REPO[@REV]/PATH` that resolves to exactly one file (if it names several, holup lists
them and exits `2`). Everything is reported as a change from A to B: "added" means present in B
only.

```bash
holup diff old.gguf new.gguf
holup diff hf://ORG/REPO/model-Q4_K_M.gguf community-Q4_K_M.gguf --diff
holup diff a.gguf b.gguf --ignore-quantization --format json
```

- Compared, in this order: the header (version, alignment, counts, file size, tensor data start,
  reader problems on one side only), metadata (keys added, removed and changed; long strings and
  arrays are shown as a length and a SHA-256 prefix, so a changed vocabulary or merges list is
  caught even at the same length), chat templates (paired by name, with the added, removed and
  edited text of [provenance](supply-chain.md#template-provenance), and `--diff` for the unified diff), the
  tokenizer (special token ids with their strings, vocabulary size, changed token strings and
  types, tokens added at the end, special tokens added or removed), tensors (names added and
  removed, shape and type changes, type counts; offsets are not compared) and the findings of the
  normal offline scan that only one file has.
- `--ignore-quantization` skips what legitimately differs between quants of one model:
  `general.file_type`, `general.quantization_version`, every `quantize.*` key, a
  `general.size_label` that differs only in case or spaces, tensor type changes and counts, file
  size and tensor data start. Names, shapes, other metadata, templates and the tokenizer are still
  compared, and the report says how many differences it ignored.
- Exit codes like diff(1): `0` no differences, `1` differences, `2` usage or I/O error (including
  a file that is not GGUF). `--format json` prints the same sections as a document with `a`, `b`
  and `ignore_quantization`; lists are capped at 200 entries with a `*_count` next to them.
  Network flags are those of remote scanning.

## Watch Hugging Face repositories

`holup watch` tells you when a Hugging Face GGUF repository changed and whether the change
matters. Reported attacks swapped a clean chat template for a poisoned one after upload, which is
what a watch catches. Run it from cron or a scheduled workflow.

```bash
holup watch --repo unsloth/Qwen3.5-9B-GGUF --repo bartowski/SmolLM2-135M-Instruct-GGUF --state watch.json
holup watch --repos-file watched-repos.txt --state watch.json --format markdown
holup watch --org ggml-org --max-repos 100 --state watch.json --format sarif --output watch.sarif
holup watch --repos-file watched-repos.txt --state watch.json --webhook https://example.com/hook
```

- What to watch: `--repo ORG/REPO` (repeatable), `--repos-file FILE` (one `hf://ORG/REPO` or
  `ORG/REPO` per line, `#` comments) and `--org NAME` (every public GGUF repository of an
  organization, from the Hub API). Repositories are followed on `main`. `--org` refuses an
  organization with more than `--max-repos` repositories (default 200) instead of watching a part
  of it.
- State: `--state FILE` is JSON with sorted keys, made to be committed and diffed. Per repository
  it records the last seen commit and, per GGUF file, the size and Hub SHA-256, the hash of the
  header bytes, the findings, and the hash, layout-normalized fingerprint and fingerprint-database
  identity of each chat template. Chat template text is kept once per repository (up to 200,000
  characters each) so a later change can be compared with it.
- Cost: one Hub API call per repository per run reads its commit and file list (with sizes and
  LFS hashes). A repository whose commit matches the state costs nothing more. When the commit
  moved, only files that are new, or whose size or Hub hash differ, are scanned, header bytes
  only, at the commit that was listed and within `--max-remote-bytes`. HTTP 429 is retried with a
  growing pause (the `Retry-After` header when there is one), up to four times. The token rules
  are those of [remote scanning](usage.md#scan-before-you-download).
- The first run for a repository records a baseline and never fails, whatever it contains; scan it
  with `holup scan` for that. Later runs report, per repository: `changed` (files added or
  removed, a file whose header or tensor data changed, a chat template changed, findings new or
  gone), `updated` (the commit moved but no GGUF file did), or `unchanged`. A changed chat
  template shows what the fingerprint database says before and after, the added, removed and
  edited text, the findings the new text introduces, and with `--diff` the unified diff. Files
  that share the same change are one row.
- Exit codes: `0` nothing new at or above `--fail-on` (default `medium`; `none` never fails),
  `1` a new finding at or above it (in a changed or added file), `2` an error: a repository that
  could not be read, a bad argument or state file, or a failed webhook. When some repositories
  fail, the others are still checked and saved, and the failed ones keep their old state. A
  repository that disappears from an organization listing is left alone.
- Formats (`--format`): `text`, `json`, `sarif` (the new findings, located at
  `hf://ORG/REPO/FILE`) and `markdown`.
- `--webhook URL` POSTs the JSON report to that URL when a repository changed or could not be read.
  This sends scan results (repository names, file names, findings and template text) to that URL,
  so use one you control. The URL must be `https` (plain `http` only for localhost), the request
  has a 10 second timeout, redirects are not followed, and no token or credential is ever sent.
- A scheduled GitHub Actions workflow that keeps the state in the repository and opens or updates
  an issue is in [`examples/holup-watch.yml`](../examples/holup-watch.yml).

## AI-BOM

Security and compliance teams have to account for the third-party models they run, in a format
their tools read. `holup bom TARGET...` writes one CycloneDX 1.6 JSON document with a
`machine-learning-model` component per file. Targets are anything the other commands take:
files, directories, URLs, `hf://` and store targets.

```bash
holup bom model.gguf --output bom.json
holup bom hf://ORG/REPO/model-Q4_K_M.gguf     # header only, nothing downloaded
holup bom ollama:// --hash                    # hash every blob in full
holup bom model.gguf --format spdx            # the same facts as SPDX 3.0 with the AI profile
```

- From the header: name (`general.name`, else the file name), version, supplier
  (`general.organization`), author, publisher (`general.quantized_by`), description, tags, base
  models as `pedigree.ancestors`, datasets and the architecture in `modelCard`, and external
  references for the repository, URL, source and base-model URLs. Keys the file does not
  declare are left out, not guessed.
- Licenses: `general.license` becomes `license.id` only when it is an SPDX id (matched
  case-insensitively against the list in the CycloneDX schema, written in the canonical case),
  otherwise `license.name`. `general.license.link` becomes the license URL.
- `holup:` properties: architecture, file type and quantization name, size label, parameter
  count and tensor type counts (from the tensor table), context length, SHA-256 of the default
  chat template (and of named ones), SHA-256 of the header (the bytes before the tensor data,
  which identifies the metadata and tensor table without hashing the weights), and finding counts
  by severity from the offline scan.
- `hashes`: for `hf://` targets the SHA-256 the Hub publishes for the file (Git LFS), with no
  download; for local and store files only with `--hash`, which streams the whole file; for
  Ollama blobs the digest in the blob name, marked `holup:hash-verified=false` until `--hash`
  confirms it. A plain URL has no hash. The BOM says where each hash came from
  (`holup:hash-source`).
- Every string from a file goes into the JSON as escaped data. Exit `0`, or `2` on errors (files
  that could be read are still described). The tests validate every BOM against the CycloneDX 1.6
  JSON schema.

`--format spdx` writes an SPDX 3.0.1 JSON-LD document with the AI profile instead: an
`ai_AIPackage` per file (`software_primaryPurpose` `model`) with the supplier and author as
`Organization` and `Person` elements, the SHA-256 in `verifiedUsing`, the download location of a
remote file, the repository and URLs as `externalRef`, and `general.license` as a
`simplelicensing_LicenseExpression` (an SPDX id, else a `LicenseRef-`) linked by
`hasDeclaredLicense`. Base models are `ai_AIPackage` elements linked by `descendantOf`, datasets
are `dataset_DatasetPackage` elements linked by `trainedOn`. SPDX has no field for the
quantization, tensor statistics, scan results, tags or publisher, so those are the same
`holup:` properties as in the CycloneDX output, in an `extension_CdxPropertiesExtension`. The
tests validate every document against the SPDX 3.0.1 JSON schema.

A BOM is an inventory, not an assessment. The finding counts come from a header-only scan.

## Write a cleaned copy

`holup sanitize FILE --output OUT` writes a cleaned copy of a local GGUF file. It never
modifies the input. Remote targets (`https://`, `hf://`, stores) are refused: download the file
first, and check the download with `holup verify`.

```bash
holup sanitize model.gguf --dry-run                     # report what would change, write nothing
holup sanitize model.gguf -o clean.gguf                 # drop the tail, strip invisible characters
holup sanitize model.gguf -o clean.gguf --remove-gaps   # also close gaps between tensors
holup sanitize model.gguf -o clean.gguf --template-from-upstream --upstream hf://ORG/REPO
holup sanitize model.gguf -o clean.gguf --template-file my.jinja
```

- By default it removes every byte after the last tensor's padding (the place appended
  executables and archives hide) and strips zero-width, bidirectional, tag and control characters
  (what `HU208` and `HU112` report) from metadata strings, string arrays and chat templates.
  Newlines, carriage returns and tabs are kept. `--keep-tail` and `--keep-invisible` switch these off.
- `--remove-gaps` closes unclaimed gaps between tensors by rewriting tensor offsets, each tensor
  kept at an aligned offset. `--zero-unclaimed` instead overwrites unclaimed bytes with zeros and
  leaves every offset alone. Both need a layout holup can size completely (known tensor types, no
  overlaps, nothing past the end of the file); otherwise they are an error, and the default tail
  removal is skipped with a note.
- Chat templates are replaced only when asked: `--template-file [NAME=]FILE` uses the text of a
  file, `--template-from-upstream` takes the upstream model's template for every template the
  file has and the upstream ships (the upstream is `--upstream`, else found as in `provenance`;
  this needs the network). The new text is analyzed, never rendered, and any rule ids it
  triggers are listed.
- Tokenizer vocabulary arrays (`tokenizer.ggml.*`) and metadata keys are never rewritten, even
  when they hold invisible characters, because that would change the vocabulary. They are
  reported as left alone. Strings that are not valid UTF-8 are kept byte for byte.
- Every metadata entry keeps its type and position, and every unchanged entry keeps its exact
  bytes. Tensor data is streamed in 8 MiB chunks, never held in memory and never recomputed.
  A file that needs no change is copied byte for byte.
- The copy goes to a temporary file in the output directory and is renamed into place, so a
  failure leaves no partial output. OUT may not be the input (symlinks and hard links are
  resolved) and an existing OUT needs `--force`. After writing, the file is read back and every
  byte is compared with the plan, tensor by tensor, unless `--no-verify` is given.
- `--dry-run` prints the same report without writing, `--format json` makes it machine readable.
  Exit codes: `0` written (or a dry run with nothing to change), `1` a dry run that would change
  something, `2` an error such as an unreadable file or an unsatisfiable option.
