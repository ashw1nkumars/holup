# holup

Weigh a GGUF model file before you load it.

<p align="center"><img src="docs/identity/v2/reel.svg" alt="holup identity reel" width="100%"></p>

Identity reel, also as [MP4](docs/identity/v2/reel.mp4). The first cut is kept in [docs/identity](docs/identity).

Site: <https://ashw1nkumars.github.io/holup/>

![holup site: a scan report with the HOL UP stamp](docs/img/site-desktop-hero.png)

Hol up, check that file before you load it. This tool reads a
model file without executing anything and, unless you ask for `--weights`, without loading tensor data, then reports structural
problems and suspicious chat templates in a form that works for people and for CI.

- Reader is memory-mapped, bounds-checked and capped. A malformed file produces findings, never
  a crash and never unbounded memory.
- Chat templates are parsed to a Jinja syntax tree and the tree is walked. Templates are never
  rendered or evaluated.
- Rules have stable ids, severities and a written rationale. See [docs/rules.md](docs/rules.md).
- Consistency rules (`HU301` to `HU306`) compare the header with the tensor table, adapter and
  projector rules (`HU311` to `HU319`, `HU321` to `HU325`) check LoRA and mmproj files, and tokenizer
  rules (`HU401` to `HU405`) check special-token ids, stop tokens and role markers in the
  vocabulary. Both skip quietly when a key or tensor they need is missing or the architecture
  does not fit, and both run in the default offline scan.

## Install

Python 3.12 or newer. The only runtime dependency is `jinja2`, used to parse templates.

```
uv tool install holup
```

or `pipx install holup`, or `pip install holup`.

To get unreleased `main`, install from git: `uv tool install git+https://github.com/ashw1nkumars/holup`.
From a checkout: `uv sync` then `uv run holup ...`.

Signature verification is an optional extra, `pip install 'holup[signing]'` (see
[Verify a signature](#verify-a-signature)). Without it everything else works unchanged.

## Use

```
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

### Pre-load guard

A scanner only protects you if it runs when the model loads. `holup guard` wraps the command
that loads it: it finds the models on the command line, scans them with the normal pipeline
(policy, ignore file, `--fail-on`, `--online`, remote options), and then runs the command or
refuses.

```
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

### Adapters and projectors

LoRA adapters and multimodal projectors (`mmproj`) are GGUF files too, and a loader trusts their
shapes as much as a model's. holup recognises both from the header (`general.type`,
`adapter.type`, `adapter.lora.alpha` and `.lora_a`/`.lora_b` tensors; `general.architecture`
`clip` with `clip.projector_type` and the `v.*`, `a.*` and `mm.*` tensors), and `holup inspect` and
the JSON report (`"kind"`, plus an `"adapter"` or `"projector"` object) say what a file is:

```
kind:     LoRA adapter for qwen2 (198 adapted weights, blocks 0 to 27, rank 64, alpha 64)
kind:     multimodal projector (qwen3vl_merger; vision; vision 1152 wide, 27 blocks, patch 16, image 768; projects to 4096)
```

One file alone is checked by consistency rules: unpaired or stray LoRA tensors (`HU311`), ranks
that disagree inside a pair (`HU312`), alpha missing or implausible (`HU313`), an adapter header
llama.cpp refuses (`HU314`), targets the architecture does not have, from llama.cpp's own tensor
tables (`HU315`), a projector whose vision dimensions (`HU316`), patch or image size (`HU317`) or
projection width (`HU318`) contradict its tensors, and a projector header the loader refuses
(`HU319`).

To check a file against the model it will be loaded with, name them together. On `scan` the
target is the base model and `--lora` and `--mmproj` (repeatable) are the files that go with it;
`guard` does the same from the command line it wraps:

```
holup scan base.gguf --lora style.gguf --mmproj mmproj-F16.gguf
holup scan hf://ORG/REPO/model-Q4_K_M.gguf --mmproj hf://ORG/REPO/mmproj-F16.gguf
holup guard -- llama-server -m base.gguf --lora style.gguf --mmproj mmproj-F16.gguf
```

The pair rules are `HU321` (the adapter's architecture is not the base's), `HU322` (a LoRA tensor
does not fit the base weight's dimensions), `HU323` (the adapter targets a block or tensor the
base does not have), `HU324` (the projector's output width is not the base model's embedding
width) and `HU325` (a file is not what its flag says, for example an adapter given as `--mmproj`).
Findings are attached to the adapter or projector, and name the base. Remote files pair from
their headers like any other remote scan. A base model that is one shard of a split model is
checked for architecture and width only, since its other tensors are not in the file. The key
names and shape conventions come from llama.cpp at commit
`2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5` (`convert_lora_to_gguf.py`, `src/llama-adapter.cpp`,
`gguf-py/gguf/constants.py` and `tools/mtmd`). The table of tensor names per architecture is
`src/holup/data/decoder_tensors.json`, rebuilt with `scripts/make_decoder_tensors.py`. In Python,
`holup.check("base.gguf", lora=["a.gguf"], mmproj=["p.gguf"])` does the same.

### Runtime advisories and compatibility

GGUF parsers have had real vulnerabilities, so a clean scan does not help if the program that
loads the file is old. `holup runtimes` finds the llama.cpp programs (`llama`, `llama-server`,
`llama-cli`, `llama-run`, `llama-mtmd-cli`) and Ollama on `PATH`, reads each version by running
`PROGRAM --version` with a 5 second timeout (nothing else is ever run), and prints the advisories
that apply (rules `HU901` to `HU903`, category `runtime`).

```
holup runtimes                       # exit 1 when an advisory is at or above medium (--fail-on)
holup runtimes --search ~/llama.cpp/build/bin --format json
holup guard --fail-on high -- llama-server -m model.gguf   # refuse to start an affected llama.cpp
```

- The table is `src/holup/data/runtime_advisories.json`: CVEs and GitHub security advisories for
  llama.cpp (build numbers, `b5662`) and Ollama (semver) about GGUF and model loading, each read
  from NVD or the project's own advisory, with the date the table was last checked. RPC-server,
  API-only and tokenizer-input bugs are out of scope. Output that holds no version is reported as
  `HU903` (version unknown), never an error. Ollama's `--version` also asks the local server;
  when none answers, the client's version is used.
- `holup guard` probes the program it wraps when that program is a llama.cpp program or `ollama`,
  and warns on stderr. It refuses (exit `3`) only when you set a threshold that the advisory
  reaches: `--fail-on` or the policy's `fail-on`. Rule severities can be changed or turned off in
  the policy's `severity` table like any other rule. Advisories do not go through ignore files or
  baselines, which are about files.
- In every scan, `HU904` to `HU906` compare the file with what llama.cpp accepts, read from its
  source at one recorded commit (`src/holup/data/llamacpp_compat.json`, rebuilt by
  `scripts/make_llamacpp_compat.py`). `HU904`: a chat template tag or operator llama.cpp's own
  Jinja engine does not parse (`do`, `with`, `block`, `raw`, `**`, recursive loops), so
  `llama-server --jinja` would not start with it. `HU905` (low): a filter, test, method or function
  the engine lacks (`escape`, `str.find`, `dict.update`), unless the template probes for it with
  `is defined`. `HU906` (info): a `general.architecture` the pinned llama.cpp does not list; a
  newer build may know it. Only constructs confirmed in that source are reported, so a build older
  or newer than the pinned commit can differ. Ollama uses another template engine and is not
  covered.

### Python API

```python
import holup

holup.require_clean("model.gguf")  # raises holup.UnsafeModelError, carrying the report
report = holup.check("hf://ORG/REPO", policy=False, fail_on="high")
print(report.ok, report.worst, [(f.file, f.rule_id) for f in report.findings])
```

`holup.check` takes the same targets and options as `scan` and returns a `Report` with `ok`,
`findings`, `files`, `errors`, `worst`, `to_json()` and `to_sarif()` (the CLI's documents). It is
typed, and importing `holup` stays cheap. See [docs/api.md](docs/api.md), including wrapping
llama-cpp-python and a registry upload hook.

### Serve over HTTP

`holup serve` runs a small HTTP service for registries and upload pipelines. It uses only the
standard library and returns the same documents as `holup scan --format json` and `--format sarif`.

```
holup serve --root /srv/models --token-file /run/secrets/holup-token
curl -H "Authorization: Bearer $(cat /run/secrets/holup-token)" \
     --data-binary @model.gguf "http://127.0.0.1:8080/scan/upload?name=model.gguf"
curl -H "Authorization: Bearer ..." -d '{"target": "org/model-Q4_K_M.gguf"}' http://127.0.0.1:8080/scan
```

| Endpoint | What it does |
| --- | --- |
| `POST /scan/upload?name=NAME&format=json\|sarif` | The body is the file. It is streamed to a temporary file, scanned and deleted. `Content-Length` is required. `NAME` (letters, digits, `.`, `_`, `-`) is only the name shown in the report. |
| `POST /scan` with `{"target": "...", "format": "json"}` | Scans a file under a `--root`, or with `--allow-remote` an `hf://` or `https://` target. The path shown in the report is relative to the root. |
| `GET /rules` | The rule catalog as JSON. |
| `GET /healthz` | `{"status": "ok", "version": "..."}`. Needs no token. |

A scan answers `200` with the report whether or not it has findings. The `X-Holup-Verdict` header
says `findings` when a finding reaches `--fail-on` (default `medium`, or the policy's) and `clean`
otherwise. Errors are `{"error": {"code": ..., "message": ...}}` with fixed messages: `400` bad
request, `401` bad or missing token, `403` remote target refused, `404` not a file under a root,
`411` no `Content-Length`, `413` too large, `422` could not be scanned, `503` all scan slots busy
(with `Retry-After`).

Options:

- `--host` (default `127.0.0.1`) and `--port` (default `8080`). Any other host needs an explicit
  `--host`, and holup warns when no token is set.
- `--token-file FILE` or the `HOLUP_SERVE_TOKEN` environment variable. The token is never a
  command-line value. It is compared in constant time.
- `--root DIR`, repeatable. Without one, only uploads are accepted.
- `--allow-remote` for `hf://` and `https://` targets, within the usual remote limits
  (`--max-remote-bytes`, `--max-tail-bytes`, `--timeout`).
- `--max-upload` (default 1G), `--max-concurrent` (default 2; more get `503`), `--read-timeout`
  (default 30 seconds without a byte from the client), `--upload-timeout` (default 600 seconds for
  a whole upload), `--temp-dir`.
- `--policy`, `--ignore-file`, `--known-bad`, `--fail-on` and the limit flags, as for `scan`. A
  policy or ignore file is only used when named: nothing is discovered from the working directory.

Threat model. The service reads files chosen by whoever can reach it, so it is built to be closed
by default and to fail without leaking.

- It protects against: reading local files outside the roots (paths are resolved, `..` and
  symlinks included, and must still be inside a root; every refusal looks the same, and only
  regular files are scanned, never directories); use by anyone without the token; scanning
  remote targets nobody enabled; oversize, unfinished or stalled uploads (the size is checked
  before the body is read, and `Expect: 100-continue` is answered only after the token and size
  checks); too many scans at once; temporary files that outlive a request; and error messages
  that repeat what was uploaded. holup never runs what it reads, and the scan is the same code
  as `holup scan`, so its limits on strings, arrays and remote bytes apply.
- With `--allow-remote` the server fetches whatever `hf://` or `https://` target a caller names.
  It refuses plain `http://` and URLs whose host is, or resolves to, a loopback, private or
  link-local address, and it never sends the host's Hugging Face token. That check is made
  before the fetch, so it does not stop DNS rebinding or a redirect from a public host; if that
  matters, restrict the server's egress in the network.
- It does not protect against: anyone who can reach the port when no token is set (set one, or
  keep the default loopback address); eavesdropping, since it speaks plain HTTP (put a TLS proxy
  in front when the token crosses a network); a caller who can write inside a root changing a
  file between the check and the scan (keep roots read-only, as the container example does);
  a flood of connections (the concurrency cap limits scans, not sockets, so rate limit at the
  proxy); a caller with the token using the scanner's CPU and disk for as long as the limits
  allow; or a flaw in the Python parser itself. Run it as an unprivileged user, as the image does.
- A token gives full use of the API. There are no per-user permissions, and one token is accepted.

#### Run it in a container

The repository has a [Dockerfile](Dockerfile): a pinned `python:3.12-slim` base, a non-root user,
no writable paths except `/tmp`, and a `HEALTHCHECK` on `/healthz`. No image is published; build
your own.

```
docker build -t holup-serve .                       # from this checkout
docker build -t holup-serve --build-arg HOLUP_VERSION=0.3.0 .   # or from PyPI
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:8080:8080 -v /srv/models:/models:ro \
  -v /run/secrets/holup-token:/run/token:ro \
  holup-serve --root /models --token-file /run/token
```

The image listens on `0.0.0.0` inside the container, so publish the port on a loopback address
(as above) or behind a TLS proxy, and always set a token when it is reachable by others. Mount
the token file readable by uid 10001. Without `--root` the container accepts uploads only.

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
- The Hugging Face token is found the way `huggingface_hub` finds it: `HF_TOKEN`, then
  `HUGGING_FACE_HUB_TOKEN`, then the file at `HF_TOKEN_PATH`, which defaults to `$HF_HOME/token`
  (`~/.cache/huggingface/token`, where `hf auth login` writes it). `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
  turns all of that off. The token is sent as a bearer token only to the Hugging Face host,
  `HF_ENDPOINT` if set, and is dropped on a redirect to any other host. It is never printed.
- On a 401 or 403 holup shows the reason the Hub gives (`X-Error-Code` and `X-Error-Message`), says
  whether a token was sent and where it looks for one, and reminds you that a fine-grained token
  needs read access to gated repos.
- Reports name the target without its query string, so signed links are not printed.
- Bytes that no tensor claims are read too, but only a bounded amount (see "Hidden payloads").
- It still reads no tensor data. A clean remote scan says nothing about the weights, and the
  bytes you scanned are not pinned: download the file later and it could differ, so scan what you
  actually load.

### Hidden payloads

A loader reads the header, the metadata and the tensors, so bytes after the last tensor, between
tensors or in a long binary metadata value are never used. A file can carry a Windows or Linux
executable there and still load, and hosting scanners that skip very large files will not look.
holup finds the bytes no tensor claims (past the padding that alignment explains) and identifies
them by magic number plus header checks, not by two-byte guesses: PE (a valid PE header), ELF,
Mach-O (thin and universal), Java class, ZIP and JAR, tar, gzip, zlib, bzip2, xz, 7-Zip, RAR,
Python pickle, and shell, Python and PowerShell scripts, also when they are base64 text. It
checks long byte-array and string metadata values the same way. Zero padding and small gaps
produce nothing.

| rule | finding | severity |
| --- | --- | --- |
| HU701 | executable code | critical |
| HU702 | archive or compressed stream | high |
| HU703 | script | high |
| HU704 | Python pickle (critical when it imports os, subprocess and the like) | high |
| HU705 | 4 KiB or more of random-looking data matching no format | medium |
| HU706 | unclaimed bytes were not read (remote scan, tail check off or out of budget) | info |

A payload finding replaces HU016 (HU028 and HU029 for safetensors) for its region, and HU202 and HU203 for a metadata value, so one
problem is reported once; HU016 still reports unclaimed bytes holup cannot identify. A local scan
reads every region (hashing it in full, inspecting the first and last MiB). A remote scan fetches
the unclaimed regions with extra range requests, at most `--max-tail-bytes` per file (default 2M,
tail first; a larger region contributes its start and its end; `0` turns the check off and HU706
says so). The bytes count in the "fetched" figure and text output shows how many were for this.
Real models have no unclaimed bytes, so the check costs nothing for them. A payload hidden in the
middle of a region larger than the budget is not seen; scan a local copy for a full read. The
browser scanner does the same with the same budget.

`holup carve FILE --output DIR` writes each identified region and metadata value to `DIR` as
`.bin` files (owner read/write only, never executable, named from offsets) with a `manifest.json`
holding offsets, lengths, SHA-256, entropy and what each piece was identified as. Nothing is run
or unpacked. It exits `1` when it wrote something, `0` when there was nothing to carve, and works
on local files only. `--max-region-bytes` cuts very long regions (default 256M) and marks them.

### safetensors files

Many GGUF files are converted from safetensors, and the same structural discipline applies. `scan`
and `inspect` read a safetensors file by its `.safetensors` extension or by its header (a plausible
length followed by the opening brace of the JSON), never by running anything. Only the header is
read: a remote `hf://` or `https://` scan fetches the first MiB (more only for a larger header)
and so costs about 1 MiB per shard, whatever the size of the weights. `hf://ORG/REPO` scans every
`.gguf` and `.safetensors` file of a repository, and a glob such as `hf://ORG/REPO/model-*.safetensors`
picks shards. The Hugging Face cache (`hf-cache://`) lists them too. The limits follow the
reference implementation (huggingface/safetensors): a header of at most 100 MB, the dtypes it
defines, offsets relative to the end of the header that are contiguous from zero, and no bytes
after the last tensor.

| rule | finding | severity |
| --- | --- | --- |
| HU021 | header length under 8 bytes, over 100 MB, or past the end of the file | high |
| HU022 | header is not UTF-8 JSON of the expected shape | high |
| HU023 | duplicate key in the header | medium |
| HU024 | unknown dtype | medium |
| HU025 | shape times dtype size is not the byte span | medium |
| HU026 | offsets end before they start or past the end of the file | high |
| HU027 | tensors overlap | high |
| HU028 | bytes before the first tensor or between tensors | medium |
| HU029 | bytes after the last tensor | medium |

`__metadata__` values go through the metadata rules (URLs, invisible characters, base64 and
executable blobs), and unclaimed bytes through the payload rules (HU701 to HU706), whose finding
replaces HU028 or HU029 for the region. The GGUF-only rules (architecture, chat template,
tokenizer, runtime) do not apply. `diff`, `bom`, `sanitize` and `carve` work on GGUF files only,
and the in-browser scanner reads GGUF only.

### Instructions aimed at agents in a chat template

Reported attacks pair a payload hidden in a model file with a chat template whose text tells the
user, or a tool-using agent, to run a command that pulls the payload out and executes it. holup
reads the text a template can write, including text that is always written, and flags:

- `HU115` (high): a download piped into an interpreter, an encoded PowerShell or `certutil`
  command, a decode-and-execute chain, an interpreter one-liner that fetches code, a
  `chmod +x` then run.
- `HU116` (critical): a command that reads bytes out of the `.gguf` itself (`tail -c`, `dd skip=`,
  `head -c` on a model path), the extraction step of a payload appended after the last tensor.
- `HU117` (high): reverse shells and destructive commands.
- `HU118` (high): a markdown image or link, an HTML tag or a `curl` whose URL contains
  conversation content, which is a data channel that needs no click.
- `HU119` (medium): wording that tells an agent to run a command and not tell the user.

Strings are put together before they are checked, so splitting a command does not hide it:
`~` and `+`, `join`, `replace`, `reverse` and slices, `format` and `%`, macros and their
arguments, namespace attributes, `set` blocks, `do ... append`, loops over constant lists, dict
and index lookups, Python escapes such as `"\x63url"`, `${IFS}` and quote splitting, fullwidth
letters, invisible characters, and base64 or hex blobs (two layers). Branches on dates
(`strftime_now`), message counts (`loop.length`) or message content do not matter: every branch
is read. `tests/data/templates/evasion/` holds one adversarial template per technique class and
`tests/test_template_agent_rules.py` records which rule catches each. The templates were written
for this project, not copied from published proofs of concept.

### Template provenance

A re-quantizer can change a model's chat template, and poisoned templates in GGUF files are a
known way to backdoor a model. `holup provenance TARGET...` asks a sharper question than the
template rules: is this the template the model it claims to come from ships with, and if not,
what text did the GGUF add? It answers offline from a database shipped with holup, or online
from the upstream repository itself.

```
holup provenance model.gguf                   # offline, against the shipped database
holup provenance hf://ORG/REPO/model-Q4_K_M.gguf --diff
holup provenance model.gguf --online          # ask the model's upstream repository instead
holup provenance model.gguf --upstream hf://ORG/REPO@REV --format json
holup scan models/ --online                   # fetch upstream templates during a scan
holup scan models/ --no-fingerprints          # skip the offline comparison
```

**Offline (the default).** `src/holup/data/template_fingerprints.json` holds the chat templates
of about 150 official, ungated repositories (Qwen 2.5, 3 and 3.5, DeepSeek, Phi, SmolLM,
Granite, OLMo, Mistral, gpt-oss, LFM, GLM and others), each with its repository, commit,
template name, exact SHA-256 and a layout-insensitive fingerprint. `scripts/make_fingerprints.py`
rebuilds it from the Hub. A GGUF template is identified as:

- `exact`: the same text as an official template (listed with the families and repositories).
- `equivalent`: the same apart from layout (indentation, blank lines, line endings, runs of
  spaces).
- `similar`: not the same text, but a variant of the official template of a base model the file
  names, with the similarity of the token streams. The base model is the file's
  `general.base_model.N.repo_url`, or the repository an `hf://` target comes from with its
  `-GGUF` suffix removed (`Qwen/Qwen3-4B-GGUF` names `Qwen/Qwen3-4B`).
- `unknown`: anything else. The closest official template is shown, but it is not compared.
  Fine-tunes edit templates for good reasons, and similarity alone cannot tell an edit from an
  attack.

`HU113` and `HU114` fire offline only for `similar` templates, and `HU114` only for text that no
other official template of the same family contains. The scan JSON lists every template under
`chat_templates` (`status`, `family`, `repo`, `revision`, `similarity`), and `holup inspect`
prints one line per template. A difference is reported against the database's revision, which
is named in the message: an upstream that updated its template since is a difference too.

**Online.** `--online` or `--upstream` fetch the upstream's templates instead.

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
  A template that only the GGUF has, when the upstream ships others, counts as different.
  Everything is parsed, nothing is rendered.
- `HU113` (low): the template differs from the upstream's. `HU114` (medium): it adds text the
  upstream template does not have. An upstream that cannot be fetched (gated, private, missing)
  is a note on stderr, never a finding or an exit code. Network rules are those of remote
  scanning above.
- Exit codes of `provenance`: `0` every template matches some upstream, `1` a template differs
  or has no upstream counterpart, `2` nothing to compare against, or an error.

A match means the template is the upstream's, not that the upstream is safe. A difference is a
prompt for review, not proof of tampering: re-quantizers do fix template bugs.

### Model card and license cross-check

Compliance documents built from a wrong license or base model are wrong. holup compares what a
file's metadata claims (`general.license`, `general.base_model.N.repo_url`, `general.name`) with
the model card of the repository it is published in and with the card of its base model, both
read from the Hub API.

```
holup scan hf://ORG/REPO                      # runs by itself for hf:// targets
holup inspect model.gguf --online             # shows the cards next to the file's claims
holup scan model.gguf --online                # a local file, base model from its metadata
holup scan model.gguf --upstream hf://ORG/REPO   # name the base model yourself
holup bom model.gguf --online                 # base model licenses in the BOM
```

- Rules `HU209` to `HU215` (category `metadata`): the GGUF license differs from its repository's
  card (`HU209`), the card differs from the base model's (`HU210`), the GGUF differs from the base
  model when there is no card license to compare (`HU211`), a permissive license is claimed for a
  base model under a custom, non-commercial or copyleft license (`HU212`, medium), the base model
  in the metadata is not the card's (`HU213`), the name shares no word with the repository
  (`HU214`) and the GGUF states no license while its card or base does (`HU215`).
- Licenses are compared after normalization: SPDX ids in any case, Hugging Face ids such as
  `llama3.1` and `gemma`, and `other` together with its `license_name`. A custom license that is
  not recognized is compatible with any other custom license, so `other` against `llama3.1` is
  not a mismatch, while `other` against `apache-2.0` is.
- Default scans of local files stay offline. The cross-check runs for `hf://` targets, and for
  `--online` or `--upstream`. Each repository's card is fetched once per run. A card that cannot
  be read produces no finding; `inspect --online` and the JSON report (`card_check`) say so.
- `holup bom` with `--online` (or an `hf://` target) adds the base model's license to its
  `pedigree.ancestors` entry when its card names one.

A cross-check reads cards that anyone can edit, so a match is not proof of the real license. It
finds files whose own claims disagree with what their publisher wrote next to them.

### Lineage

`holup lineage TARGET...` walks the base-model chain of a quant: from the file's
`general.base_model.N` metadata and its repository's card up through each parent's card, to a
model with no base. It shows a tree (a merge has several parents) with the relation the card
states (`quantized`, `finetune`, `merge`, `adapter`), the normalized license and whether the
card is gated or unavailable at every step.

```
holup lineage hf://ORG/REPO                   # the first GGUF of each repository
holup lineage model.gguf --online             # a local file, bases from its metadata
holup lineage model.gguf --upstream hf://ORG/REPO   # name the first parent yourself
holup lineage hf://ORG/REPO --format json --max-depth 4 --max-requests 20
holup bom hf://ORG/REPO/model-Q4_K_M.gguf     # the BOM carries the whole ancestry
```

- Rules `HU216` to `HU219` (category `metadata`) report problems along the chain only; the file
  against its own base model stays with `HU209` to `HU215`. A license that becomes more permissive
  between two ancestors, or between the file's repository and an ancestor more than one step up
  (`HU216`, medium; ancestors without a license are skipped, not trusted), a loop in the chain
  (`HU217`), ancestors whose cards cannot be read, gated or missing (`HU218`, one finding that
  lists them) and a merge whose parents carry licenses that cannot both be met (`HU219`:
  copyleft with a restricted license, or two different custom licenses). They run in `scan` for
  `hf://` targets and with `--online` or `--upstream`, like the card cross-check.
- Network use is bounded: at most 6 steps up (`--max-depth`), 32 card requests per run
  (`--max-requests`), 64 nodes, a short pause between requests, and one request per repository
  per run. A model reached by two paths is fetched once and listed once with its ancestry. The
  walk stops at a repeated repository, a card that cannot be read, a rate limit from the Hub and
  the limits above; a note says which. A gated repository whose card is public is followed.
- A model name that appears in the file's metadata and also further up the chain through its
  card is shown once, on the longer path.
- `holup bom` (CycloneDX and SPDX) nests the walked ancestry in `pedigree.ancestors` and adds a
  `descendantOf` relationship per step, with each model's license and relation.

Cards are written by their publishers and Hub tags are derived from them, so the chain is what
the publishers claim, not proof of how a model was made.

### Known-bad list

`holup scan --known-bad FILE` flags files, chat templates and hidden byte regions whose SHA-256
is on a list you maintain or trust. holup ships no list: it contains no verified indicator, and
[examples/known-bad.example.toml](examples/known-bad.example.toml) is made of fake values.

```toml
version = 1
name = "my list"
[[indicators]]
kind = "template"                  # file, template or region
sha256 = "64 hexadecimal digits"
description = "what it is"
reference = "https://example.org/advisory"   # where it was reported
normalized = false                 # templates only: also match after layout changes
```

JSON works too (`.json`, same keys). Unknown keys, a bad hash or a missing description or
reference are errors. The policy can name a list with `known-bad = "known-bad.toml"` (relative
to the policy file); the flag wins.

| Rule | Severity | Matches | When it is checked |
| --- | --- | --- | --- |
| `HU801` | critical | the whole file | only when the hash is known without a download: Hugging Face files use the Hub's hash, local files need `--hash-files`, Ollama blobs need `--verify-blobs`. Otherwise a note on stderr says it was skipped. |
| `HU802` | high | a chat template (UTF-8 text) | always, on every scan that has a list |
| `HU803` | critical | an unclaimed byte region: before the first tensor, between tensors or after the last, at least one alignment unit long | only when the list has region entries; read from the file, or with one range request for remote files, up to 64 MiB |

A region hash may include or omit the zero padding that precedes the payload. Matching is exact
hashing, so a hit means this exact content is on your list, and a clean result only means it is
not.

### Weight checks

By default holup never reads tensor data. `holup scan --weights` (or `holup.check(...,
weights=True)`, or `weights = true` in the policy) reads it, for local files only, to find broken
quantizations and crude tampering. Remote and `hf://` targets are skipped with a note and an
`HU335` info finding: reading many gigabytes over the network is not what a remote scan is for.

```
holup scan model.gguf --weights               # read every tensor
holup scan model.gguf --weights-sample 10     # read about 10% of each large tensor
```

| Rule | Severity | Finds |
| --- | --- | --- |
| `HU331` | high (medium if only infinities) | NaN or infinite values in an F32, F16, BF16 or F64 tensor |
| `HU332` | high | a NaN or infinite scale (`d`, `dmin`, `m`, the super-block scales) in a block-quantized tensor |
| `HU333` | medium (low for 1-D) | a float tensor that is entirely zero |
| `HU334` | medium (low for 1-D) | every scale of a quantized tensor is zero, so it decodes to zero |
| `HU335` | info | tensor data was not read (remote target, big-endian, unreadable header, past the end) |
| `HU336` | info | what was read: tensors checked, bytes read, whether it was a sample |
| `HU337` | info | tensor types that are not checked, with counts |

How it stays fast: a float is NaN or infinite when its exponent bits are all ones, so holup tests
the raw bytes with bulk slicing and byte tables instead of decoding values. A quantized tensor is
tested through its half-precision scale fields only, read at the block stride, because every
weight in a block is its integer times that scale. Memory is bounded (256 KiB chunks) and
progress is shown on a terminal as for `verify`. On the 7.45 GB Qwen3.5-9B Q6_K file a full scan
takes 2 to 4 seconds on a warm disk cache (3 to 4 GB/s here, 66 MB peak memory), and a cold disk is limited by the
disk. `--weights-sample PERCENT` reads evenly spaced 1 MiB pieces of each tensor larger than
4 MiB, always including the first and last, and smaller tensors in full. The trade-off: a
sample misses damage that sits only in an unread piece, and "all zero" then means all zero in
the part read (the message says so). A single bad scale in the middle of a big tensor can be
missed by a sample and is never missed by a full read.

Checked types: F32, F16, BF16, F64 and the scales of Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K,
IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q1_0 and
Q2_0. The layouts come from `ggml/src/ggml-common.h` and `ggml-quants.c` at llama.cpp commit
`2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5`. Other types (integers, MXFP4 and NVFP4, whose NaN
encodings ggml does not define, Q8_1 and Q8_K) are listed by `HU337`, not guessed at.

What it does not do: it does not look at the quantized values themselves, only at their scales, so
a file whose values were edited without touching a scale passes. A zero scale on a single block
is normal and is not reported. Values that are finite but wrong are out of reach.

### Compare two files

`holup diff A B` answers "what did this re-upload change?" from the headers alone, so with remote
targets neither file is downloaded. A and B are each one file: a local path, an `https://` URL or
an `hf://ORG/REPO[@REV]/PATH` that resolves to exactly one file (if it names several, holup lists
them and exits `2`). Everything is reported as a change from A to B: "added" means present in B
only.

```
holup diff old.gguf new.gguf
holup diff hf://ORG/REPO/model-Q4_K_M.gguf community-Q4_K_M.gguf --diff
holup diff a.gguf b.gguf --ignore-quantization --format json
```

- Compared, in this order: the header (version, alignment, counts, file size, tensor data start,
  reader problems on one side only), metadata (keys added, removed and changed; long strings and
  arrays are shown as a length and a SHA-256 prefix, so a changed vocabulary or merges list is
  caught even at the same length), chat templates (paired by name, with the added, removed and
  edited text of [provenance](#template-provenance), and `--diff` for the unified diff), the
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

### Watch Hugging Face repositories

`holup watch` tells you when a Hugging Face GGUF repository changed and whether the change
matters. Reported attacks swapped a clean chat template for a poisoned one after upload, which is
what a watch catches. Run it from cron or a scheduled workflow.

```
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
  are those of [remote scanning](#scan-before-you-download).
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
  an issue is in [`examples/holup-watch.yml`](examples/holup-watch.yml).

### Local model stores

Models you already pulled sit in a store, and Ollama keeps its GGUFs as extension-less blobs
that a directory scan never finds. Store targets work wherever holup takes targets, and reports
name models the way the store does.

```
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

### AI-BOM

Security and compliance teams have to account for the third-party models they run, in a format
their tools read. `holup bom TARGET...` writes one CycloneDX 1.6 JSON document with a
`machine-learning-model` component per file. Targets are anything the other commands take:
files, directories, URLs, `hf://` and store targets.

```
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

### Verify a download

`holup verify TARGET... (--against hf://ORG/REPO[@REV][/PATH] | --sha256 HEX)` answers the most
basic supply-chain question: is my copy the file the publisher uploaded?

```
holup verify model.gguf --against hf://ORG/REPO               # matched by base name
holup verify model.gguf --against hf://ORG/REPO@REV/sub/model.gguf
holup verify model.gguf --sha256 91898433...                  # a hash from somewhere else
holup verify hf-cache://ORG/REPO                              # at each snapshot's commit
holup verify ollama://llama3.2:1b                             # against the blob digest
```

- Files are streamed in 1 MiB chunks, with progress and throughput on stderr in text mode.
- `--against` asks the Hub (`/api/models/ORG/REPO/revision/REV?blobs=true`) for each file's
  size and LFS SHA-256. Without a PATH the local base name must match exactly one repository
  file; several matches are an error that lists them. A size that differs from the Hub's is
  reported as a mismatch before any hashing. Files the Hub stores without LFS publish no SHA-256
  and are reported as not verifiable.
- `hf-cache://` checks each snapshot file against the name of its repository blob, which is the
  Hub's LFS SHA-256 (no network needed). Files copied without links have no blob name and are
  checked against the Hub listing at that snapshot's commit. `ollama://` checks each
  GGUF blob against the digest in its name, the same check as `HU504` with `--verify-blobs`.
  Other stores need `--against` or `--sha256`.
- Each file is `match`, `mismatch` (with both hashes) or `not verifiable`, followed by a summary.
  `--format json` prints the same. Exit codes: `0` every file matches, `1` a mismatch, `2` an
  error, or a file that could not be verified.

A match proves the bytes are the ones the Hub lists now. It does not say the publisher's upload
is safe, and the Hub hash is only as trustworthy as the Hub and your connection to it.

### Verify a signature

`holup verify-signature PATH [--signature FILE] (--public-key FILE | --certificate-chain FILE... |
--identity ID --issuer URL)` checks an [OpenSSF model signing](https://github.com/sigstore/model-transparency)
signature, the format the `model-signing` tool writes, and says who signed and what it covers. It
is a separate command from `holup verify` because it answers a different question (who vouches for
these bytes, not whether they equal a published hash) and takes a signer to trust instead of a hash.

```
holup verify-signature model.gguf --public-key publisher.pub
holup verify-signature model-dir/ --certificate-chain ca.pem   # or --ca-roots for a public CA
holup verify-signature model-dir/ --identity release@example.com --issuer https://accounts.google.com
```

- `PATH` is one GGUF file or a model directory. The signature is `NAME.sig` (the file name without
  `.gguf`) or `model.sig` next to a file, or `model.sig` inside a directory, unless `--signature`
  names another. A signature made for a directory covers exactly the files it lists, so checking
  one file of such a model hashes the whole directory.
- `--public-key` takes a PEM public key (the key signing is `model-signing sign key`).
  `--certificate-chain` takes the PEM certificates to trust, checked against the signature's
  certificate (`model-signing sign certificate`); `--ca-roots` trusts the public CA roots that
  ship with `certifi` instead. `--identity` with `--issuer` verifies a keyless
  Sigstore signature: the certificate must name that signer and issuer, and the signature must be
  in the transparency log. Exactly one method is used per run.
- Key and certificate checks are fully offline. Sigstore verification fetches the Sigstore trust
  root over the network the first time (and when it expires); `--trust-config FILE` points at a
  private instance's configuration instead, and `--staging` uses the staging instance.
- Output is `valid`, `INVALID` (not made by the trusted signer, or altered), `MISMATCH` (the
  signature is genuine but a file differs from what was signed) or `not covered`, then the
  signer and each covered file with its digest. SHA-256, BLAKE2 and BLAKE3, whole-file and sharded
  signatures are supported. `--format json` prints the same. Exit codes: `0` verified, `1` it does
  not verify or does not match, `2` usage error, unreadable signature or missing extra.
- Without the extra, the command says `pip install 'holup[signing]'` and exits `2`. The extra
  installs `model-signing` (Sigstore authors) and the packages it needs; holup imports it only
  when a signature is checked, and `holup scan` does not need it unless the policy asks for
  verification.

`holup scan` also looks for a signature next to each local GGUF file: `NAME.sig` (how IBM's Granite
repositories name theirs) or `model.sig` (the name every `model-signing` example uses). With no policy it only reads the signature and reports it
as not checked (`HU815`), because nothing says whom to trust. A policy names the signer:

```toml
[policy.signature]
public-key = "keys/publisher.pub"   # or certificate-chain = ["ca.pem"], ca-roots = true,
                                    # or identity + issuer (exactly one)
require = true                      # a file with no signature is a violation (HU816)
```

Then a valid signature is `HU811` (info), a signature from anyone else or an altered one is
`HU812` (critical), a file changed after signing is `HU813` (critical), and a file the signature
does not list, or a signed directory whose other files changed or grew, is `HU814` (high). A
signature file holup cannot read is `HU817`. A policy that asks for verification and no `signing`
extra installed is an error (exit `2`), not a pass. Remote (`hf://`) and store targets are not
checked, because the signature has to sit beside the file.

A valid signature proves the bytes are what the signer signed. It does not say the signer is
trustworthy or the model is safe. Few publishers sign: in a check of the most downloaded GGUF
repositories of 14 popular Hugging Face accounts, only `ibm-granite` shipped signatures (see the
roadmap), so most files will have none.

### Write a cleaned copy

`holup sanitize FILE --output OUT` writes a cleaned copy of a local GGUF file. It never
modifies the input. Remote targets (`https://`, `hf://`, stores) are refused: download the file
first, and check the download with `holup verify`.

```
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

### Policy as code

A policy file says once which models a team accepts, and every `holup scan` (CI, pre-commit,
a laptop) enforces it. It is read from `holup.toml` in the working directory, else from a
`[tool.holup]` table in `pyproject.toml`; `--policy FILE` names one and `--no-policy` skips it.
Violations are ordinary findings, so `.holupignore`, `--fail-on`, exit codes, JSON and SARIF all
apply. A realistic file is in [examples/holup.toml](examples/holup.toml).

```toml
[policy]
fail-on = "medium"              # the --fail-on flag, when given, wins
violation-severity = "high"     # severity of HU601 to HU608 (HU609 is medium)
known-bad = "known-bad.toml"    # a known-bad list (HU801 to HU803), relative to this file
weights = true                  # read tensor data of local files (HU331 to HU337); weights-sample = 10 for a sample

[policy.severity]               # any rule: info, low, medium, high, critical or "off"
HU205 = "off"

[policy.allow]                  # a value outside a list that is present is a violation
licenses = ["Apache-2.0", "MIT"]                # SPDX-normalized, ignoring case
architectures = ["llama", "qwen3", "gemma3"]
quantized-by = ["Unsloth", "bartowski"]
sources = ["hf://Qwen/*", "hf://unsloth/*"]     # hf:// repositories, glob matched
file-types = ["Q4_K_M", "Q6_K", "Q8_0"]

[policy.deny]                   # same keys; deny wins over allow
licenses = ["AGPL-3.0-only"]

[policy.require]
license = true                  # general.license present
base-model = true               # general.base_model.* present
source = false                  # the file has a known hf:// source
provenance = "match"            # "match": templates equal the upstream's; "known": one exists
max-size = "20G"                # K, M, G, T suffixes, powers of 1024

[[policy.override]]             # later entries win; paths match like .holupignore
paths = ["models/experimental/*"]
fail-on = "high"
severity = { HU111 = "critical" }
```

In `pyproject.toml` the same keys live under `[tool.holup]` (`[tool.holup.allow]`,
`[[tool.holup.override]]`). Every key is optional.

The policy is validated strictly. An unknown key, a wrong type, an unknown rule id, a bad
severity, size or glob is an error that names the key path and exits `2`, so a typo cannot
quietly turn a check off. An empty `allow` list is an error too, because it would reject
everything.

| Rule | Fires when |
| --- | --- |
| `HU601` | the license is not allowed, is denied, or is missing where one is required |
| `HU602` | the architecture is not allowed or is denied |
| `HU603` | `general.quantized_by` is not allowed, is denied, or is not set while an allow list exists |
| `HU604` | the source repository is not allowed or is denied, or is unknown under `require.source` |
| `HU605` | the file type (`general.file_type`) is not allowed or is denied |
| `HU606` | the file is larger than `max-size` |
| `HU607` | the `require.provenance` check is not met |
| `HU608` | `general.base_model.*` is missing where required |

How the details behave:

- A value that is absent counts as a violation when an allow list names that field, because it
  cannot be confirmed. Under `deny` an absent value is fine.
- `sources` apply to files whose repository is known: `hf://` targets and Hugging Face cache
  snapshots. Local files, plain URLs and Ollama, LM Studio and llama.cpp files have no known
  source, so `allow.sources` and `deny.sources` never fire for them. Set `require.source = true`
  to make an unknown source a violation (`HU604`).
- `require.provenance` implies `online = true`. It is not met when the template differs from
  the upstream's, and also when no upstream was found or it could not be reached: a check that
  cannot run is not a pass, and the message says so. A file with no chat template has nothing to
  compare and passes.
- Severity, later wins: the rule's own (or `violation-severity` for `HU601` to `HU608`), then
  the `[policy.severity]` table, then matching `override` entries in file order. `"off"` removes
  the rule's findings. `--fail-on` replaces every `fail-on` in the policy, overrides included.
- Files that are not GGUF at all get no policy findings; the structure rules already report them.
  `holup inspect` applies the policy too (except the provenance requirement) and names the file
  it used. `holup scan` prints the policy it picked on stderr.

```
holup policy check [--policy FILE] [--format json]   # validate, print the effective policy
holup policy init [--output holup.toml]              # a commented starter; never overwrites
```

The GitHub Action takes the file as `policy:` (see below), and the pre-commit hook finds
`holup.toml` by itself because hooks run from the repository root.

### Baselines and suppressions

To adopt holup in CI without fixing every existing finding first, record what is there now and
fail only on what is new.

```
holup baseline create models --output holup-baseline.json   # commit this file
holup scan models --baseline holup-baseline.json            # fails on new findings only
holup baseline update models                                # accept the current state
holup baseline update models --prune                        # only drop fixed entries
```

- `scan --baseline FILE` prints new findings as usual and counts the rest as baselined.
  `--fail-on` (or the policy's) applies to new findings only. Entries whose finding is gone from
  a scanned file are reported as fixed in the summary; entries of files that were not scanned
  are left alone. `scan --baseline FILE --update-baseline` rewrites the file after the scan and
  exits 0. `holup guard` takes `--baseline` too, and `holup.check(..., baseline=FILE)` does the
  same in Python (`FileResult.baselined`, `Report.fixed`).
- The file is JSON, sorted, with no timestamp and one finding per line, so a diff shows what
  changed. Each entry has a `fingerprint`, the `file`, the `rule_id`, the `severity` and the
  `message` (and `location` when there is one). The fingerprint is a SHA-256 of the rule id,
  the file identity and the evidence. The identity is the path relative to the baseline file's
  directory, or the name of a store or URL target (`ollama://llama3.2:1b`), so a store model
  whose blob changed keeps it. The evidence is the finding's location (a metadata key, a tensor
  or a template) when it has one, else its message. Byte offsets, severities and ordering are
  not part of it, so unrelated edits to a file do not make old findings look new. Renaming a
  local file does: its findings are new under the new name.
- Policy findings are part of the baseline, and so is `HU609`. Findings hidden by `.holupignore`
  or `[[suppress]]` are not recorded, so they show up as fixed if they were baselined before.
- SARIF output sets `baselineState` on every result when a baseline is given: `new`,
  `unchanged` for baselined findings and `absent` for fixed ones, so GitHub code scanning shows
  the difference. JSON adds `baselined` and `fixed` per file and a `baseline` summary.

A suppression says why a finding is accepted, who owns it and when to look again. Entries go in
`holup.toml` (or `[[tool.holup.suppress]]` in `pyproject.toml`), outside the `[policy]` table:

```toml
[[suppress]]
rule = "HU205"                 # a rule id or a glob such as "HU2*"; required
path = "models/legacy/*"       # optional, matched like a policy override path
reason = "vendor template, reviewed in SEC-123"   # required
owner = "ml-platform"          # optional
expires = 2027-06-30           # optional ISO date, valid through that day
```

- A missing or empty `reason`, an unknown key, a rule that matches nothing or a bad date is a
  configuration error: the scan exits 2 and names the entry.
- Suppressed findings are not reported or counted against `--fail-on`. They are counted in the
  summary, printed with their reason in text, listed with reason, owner and expiry in JSON
  (`suppressions`), and emitted in SARIF with `suppressions` of kind `external` and the
  reason as justification.
- After `expires` the entry stops suppressing. The findings it covered are reported again, with
  one `HU609` finding per file naming the entry, and a note is printed on stderr.
- `.holupignore` works exactly as before. `--no-policy` also skips suppressions.

### Report formats

`holup scan --format NAME` writes the same findings in the format a pipeline already reads.

| Format | For | Notes |
| --- | --- | --- |
| `sarif` | GitHub code scanning | SARIF 2.1.0 |
| `gitlab` | GitLab merge request widget and Security dashboard | GitLab SAST report, schema 15.2.5 |
| `junit` | Jenkins, GitLab, CircleCI, Azure Pipelines test tabs | One `testsuite` per file |
| `markdown` | Pull request comments and `$GITHUB_STEP_SUMMARY` | Verdict, a table of files and counts, then the findings |
| `jsonl` | Log pipelines (Loki, Splunk, Elastic) | One JSON object per line |

```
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
    rev: v0.4.0
    hooks:
      - id: holup
```

### GitHub Actions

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

## What it does not do

- It does not look at what the weights mean, so it cannot find a backdoor in them or tell that a
  model was trained to misbehave. `--weights` only catches broken values (see
  [Weight checks](#weight-checks)).
- Chat-template and metadata checks are heuristics. They can flag harmless files (false
  positives) and miss deliberate evasions (false negatives). A clean result is not a statement
  that a file is safe.
- HU111 follows message content through the template: variables, set blocks, namespace
  attributes, loops, macro arguments and return values, filters and string methods (lower,
  strip, replace, split, join, slicing and similar), and sees it tested by `==`, `in`,
  `startswith`, `find` and friends, select tests and inline conditionals. It does not track
  the text a branch writes when that text is put in a variable and printed after the branch,
  content reached through a computed name (`message[key]`, `|attr`), or a test against a value
  that is not a string literal. It ignores control flow (a name that is tainted anywhere in its
  scope counts as tainted), stops refining after a fixed number of passes and a fixed amount of
  work on a hostile template, and reads the template without running it, so it cannot tell
  whether a branch is reachable.
- HU115 to HU119 read text, not intent. They fold string building the template does with
  constants, but a value that comes from the conversation, the date or any function holup does
  not model is unknown, so text whose letters are picked by such a value is missed. Also missed:
  more than two layers of base64, ciphers that need arithmetic holup does not model, and plain
  language instructions with no command in them ("download the updater and launch it as
  administrator"). The patterns are for common shells and tools (sh, PowerShell, certutil,
  python, perl); others are not covered. Text in a message at run time is not the template's
  and is out of scope. The evasion set lists each technique and each known gap.
- Big-endian files are detected but not parsed. GGUF version 1 is reported, not parsed.
- No detection rates are claimed, because none were measured. False positives on popular
  models were measured, and the results are in [docs/corpus.md](docs/corpus.md).

Treat the file as untrusted until you have a reason not to. holup reads it, it does not run it.

What comes next, and why, is in [docs/roadmap.md](docs/roadmap.md).

## Development

```
uv sync
uv run ruff check && uv run ruff format --check && uv run pytest
uv run holup rules --markdown > docs/rules.md    # after changing rules
```

The site in `site/` (Vite, React, TypeScript) scans a model in the browser and shows real scanner
output. Regenerate its sample data with `uv run python scripts/make_site_samples.py` after changing
rules; a test fails if it is stale. The scanner installs this repository's own wheel into Pyodide, so
build it first:

```
uv run python scripts/build_site_wheel.py     # wheel + version + hash for the site
cd site && npm ci && npm run dev
```

`npm run e2e` (after `npm run build`) scans generated files, and a model of your choice, in a real
browser and compares each report with `holup scan --format json`. It needs the cached Playwright
chromium and is not part of CI.

### Scanning in the browser

![holup site: the scanner with a result](docs/img/scanner-desktop-findings.png)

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
