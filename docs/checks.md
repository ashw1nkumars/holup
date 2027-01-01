# What holup checks

The checks that read a file's structure, bytes, chat template and tensors. Every rule is listed in [rules](rules.md).

## Adapters and projectors

LoRA adapters and multimodal projectors (`mmproj`) are GGUF files too, and a loader trusts their
shapes as much as a model's. holup recognises both from the header (`general.type`,
`adapter.type`, `adapter.lora.alpha` and `.lora_a`/`.lora_b` tensors; `general.architecture`
`clip` with `clip.projector_type` and the `v.*`, `a.*` and `mm.*` tensors), and `holup inspect` and
the JSON report (`"kind"`, plus an `"adapter"` or `"projector"` object) say what a file is:

```text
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

```bash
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

## Hidden payloads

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

## safetensors files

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

## Instructions aimed at agents in a chat template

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

## Weight checks

By default holup never reads tensor data. `holup scan --weights` (or `holup.check(...,
weights=True)`, or `weights = true` in the policy) reads it, for local files only, to find broken
quantizations and crude tampering. Remote and `hf://` targets are skipped with a note and an
`HU335` info finding: reading many gigabytes over the network is not what a remote scan is for.

```bash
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

## Runtime advisories and compatibility

GGUF parsers have had real vulnerabilities, so a clean scan does not help if the program that
loads the file is old. `holup runtimes` finds the llama.cpp programs (`llama`, `llama-server`,
`llama-cli`, `llama-run`, `llama-mtmd-cli`) and Ollama on `PATH`, reads each version by running
`PROGRAM --version` with a 5 second timeout (nothing else is ever run), and prints the advisories
that apply (rules `HU901` to `HU903`, category `runtime`).

```bash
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
