# Usage

The commands, the remote and store targets they accept, and the report formats.

## Commands

```bash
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
holup baseline create . --output holup-baseline.json   # then `scan --baseline` fails only on new findings
holup policy init --output holup.toml         # write a starter policy; `holup policy check` validates it
holup guard -- llama-server -m model.gguf     # scan the models a command loads, then run it
holup runtimes                                # llama.cpp and Ollama on this machine, with known GGUF parser advisories
holup watch --repo ORG/REPO --state watch.json   # what changed in a Hugging Face repo since the last run
holup serve --root models/ --token-file token       # scan over HTTP: uploads and files under --root
holup rules                                   # the rule catalog; `holup rules HU111` explains one
```

Exit codes: `0` clean, `1` findings at or above `--fail-on` (default `medium`), `2` usage or I/O
error. Formats: `text`, `json`, `sarif` (SARIF 2.1.0, with a `security-severity` per rule), `gitlab`,
`junit`, `markdown` and `jsonl` (see [Report formats](#report-formats)).

Limits are configurable with `--max-string-bytes`, `--max-array-length` and `--max-array-depth`.

## Scan before you download

`scan`, `inspect` and `template` also take remote targets, mixed freely with local paths:

```bash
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
- The Hugging Face token is found the way `huggingface_hub` finds it: `HF_TOKEN`, then
  `HUGGING_FACE_HUB_TOKEN`, then the file at `HF_TOKEN_PATH`, which defaults to `$HF_HOME/token`
  (`~/.cache/huggingface/token`, where `hf auth login` writes it). `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
  turns all of that off. The token is sent as a bearer token only to the Hugging Face host,
  `HF_ENDPOINT` if set, and is dropped on a redirect to any other host. It is never printed.
- On a 401 or 403 holup shows the reason the Hub gives (`X-Error-Code` and `X-Error-Message`), says
  whether a token was sent and where it looks for one, and reminds you that a fine-grained token
  needs read access to gated repos.
- Reports name the target without its query string, so signed links are not printed.
- Bytes that no tensor claims are read too, but only a bounded amount (see [Hidden payloads](checks.md#hidden-payloads)).
- It still reads no tensor data. A clean remote scan says nothing about the weights, and the
  bytes you scanned are not pinned: download the file later and it could differ, so scan what you
  actually load.

## Local model stores

Models you already pulled sit in a store, and Ollama keeps its GGUFs as extension-less blobs
that a directory scan never finds. Store targets work wherever holup takes targets, and reports
name models the way the store does.

```bash
holup scan ollama://                          # every Ollama model
holup scan ollama://llama3.2:1b               # one tag (ollama://llama3.2 takes every tag)
holup scan ollama://hf.co/ORG/REPO:Q4_K_M     # a model pulled from Hugging Face
holup scan lmstudio://PUBLISHER/REPO          # or lmstudio:// for all
holup scan hf-cache://ORG/REPO                # or hf-cache:// for all
holup scan llamacpp://                        # llama.cpp's download cache
holup scan --stores                           # all four; --ollama --lmstudio --hf-cache --llamacpp
holup stores [--format json]                  # roots, model and file counts, size; scans nothing
holup scan models/ --by-magic                 # also take files without .gguf that start with GGUF
```

- Roots: `$OLLAMA_MODELS` or `~/.ollama/models`; `~/.lmstudio/models` (or the `downloadsFolder` in `~/.lmstudio/settings.json`, tried first), the legacy
  `~/.cache/lm-studio/models`; `$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`;
  `$LLAMA_CACHE` or `~/Library/Caches/llama.cpp` (macOS) or `~/.cache/llama.cpp`. llama.cpp b8498
  and later downloads (`-hf`) into the Hugging Face cache unless `LLAMA_CACHE` is set, so
  `hf-cache://` covers them; `llamacpp://` then only finds older builds' flat files. With
  `LLAMA_CACHE` set, recent builds write the Hugging Face layout there and `llamacpp://` names
  those files like `hf-cache://` does. A store that is not there is a note on stderr. A name that matches nothing exits `2`, like a missing path.
- Names: `ollama://llama3.2:1b` (the default registry and `library/` are left out),
  `lmstudio://PUBLISHER/REPO/file.gguf` (the embedding model LM Studio bundles under
  `~/.lmstudio/.internal/bundled-models` is `lmstudio://bundled/PUBLISHER/REPO/file.gguf`), `hf-cache://ORG/REPO@abc1234/file.gguf` (the first seven
  characters of the snapshot commit; with several snapshots a note says which one `refs/main`
  points to) and `llamacpp://file.gguf` (or `llamacpp://ORG/REPO@abc1234/file.gguf` for the hub layout). They are used in text, JSON and SARIF.
- Ollama packages carry more than the GGUF. Every GGUF layer is scanned (`#projector` and
  `#adapter` are added to the name), and the text layers are checked: `HU501` (high) invisible
  characters in the template, system prompt or messages, `HU502` (medium) a URL in the system
  prompt or template, `HU503` (info) the package sets a system prompt, which is shown escaped,
  and `HU504` (high) a layer whose content does not match its digest. Text layers are always
  verified. GGUF blobs are verified only with `--verify-blobs`, which hashes them in full and
  prints progress to stderr in text mode.
  A package with no usable model layer is still reported under its name, with the findings of
  its text layers, and a note says the model is missing.
- Manifests are untrusted. A manifest over 1 MiB, malformed JSON, a digest that is not
  `sha256:` and 64 lowercase hex digits, or a blob or manifest that resolves outside the store
  is refused for that model with exit `2`; the rest of the store is still scanned. The same
  goes for a Hugging Face cache link chain that leaves the cache root (links through the
  cache-wide shared blob folder of huggingface_hub 2.x are fine). Nothing in a store is
  written.

## Report formats

`holup scan --format NAME` writes the same findings in the format a pipeline already reads.

| Format | For | Notes |
| --- | --- | --- |
| `sarif` | GitHub code scanning | SARIF 2.1.0 |
| `gitlab` | GitLab merge request widget and Security dashboard | GitLab SAST report, schema 15.2.5 |
| `junit` | Jenkins, GitLab, CircleCI, Azure Pipelines test tabs | One `testsuite` per file |
| `markdown` | Pull request comments and `$GITHUB_STEP_SUMMARY` | Verdict, a table of files and counts, then the findings |
| `jsonl` | Log pipelines (Loki, Splunk, Elastic) | One JSON object per line |

```bash
holup scan models/ --format gitlab --output gl-sast-report.json
holup scan models/ --format junit --output holup-junit.xml
holup scan models/ --format markdown >> "$GITHUB_STEP_SUMMARY"
holup scan models/ --format jsonl | your-log-shipper
```

- `gitlab`: GitLab SAST report 15.2.5, validated in the tests against the vendored schema. Each
  vulnerability has an `id` (a UUIDv5 of the finding's baseline fingerprint) and a primary
  identifier made from the same fingerprint, so GitLab tracks it across runs and moved byte
  offsets do not make it new. `location.file` is the path as scanned, relative to the working
  directory when it lies inside it. Severities map `info` to `Info`, `low` to `Low`, and so on.
  Only new findings are listed (see below); the scan messages say how many were baselined or
  suppressed. Add it to a job with `artifacts: reports: sast: gl-sast-report.json`.
- `junit`: the Ant JUnit schema, validated in the tests against the vendored XSD. One
  `testcase` per finding (`name` is the rule id and the location, `classname` is
  `holup.CATEGORY`). A finding at or above the file's `--fail-on` limit (or the policy's) is a
  `failure`; a lower one is a passing case with its text in `system-out`. A file with no
  findings has one passing case. A target that could not be scanned is a suite with one
  `error`. Times are `0`: holup does not time findings.
- `markdown`: starts with `### holup scan` and a verdict line (`pass`, `fail` or `error`), then
  a table of files and counts by severity, then each file's findings. Every string that came
  from a model, a path or a policy is shown as an inline code span after control and invisible
  characters are made visible, so Markdown, HTML, links, images, mentions and bare URLs in a
  model file cannot render. At most 100 findings are listed. In GitHub Actions, set the action's
  `step-summary: true` or write it yourself as above.
- `jsonl`: one object per line with `type` `finding` (`state`, `file`, `rule_id`, `severity`,
  `category`, `message`, `location`, `offset`, `fingerprint`, and `reason`, `owner`, `expires`
  for a suppressed one), `fixed` (a baseline entry whose finding is gone) or `error` (a target
  that could not be scanned). Newlines, U+2028 and control characters in a string are JSON
  escapes, so one finding is always one line. A clean scan writes nothing.

Baselines and `[[suppress]]` entries work in every format, and `--fail-on` and the exit codes
are the same in every format. `gitlab` leaves baselined and suppressed findings out, because
GitLab keeps its own state for a vulnerability. `junit` writes them as `skipped` cases
(`baselined`, or `suppressed: REASON`), and `jsonl` as findings with `state` `baselined` or
`suppressed`. `markdown` counts the baselined ones and lists the suppressed ones with their
reason. `junit`, `markdown` and `jsonl` note findings that are fixed since the baseline.
