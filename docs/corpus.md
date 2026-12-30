# Corpus: holup on the most-downloaded GGUF models

This is a **false-positive measurement on popular models. It is not a detection rate.** A rule
that fires on popular, legitimate files trains people to ignore holup, so every rule was run on
the models people actually download, and every finding was triaged by reading the evidence.
Nothing here says how many malicious files holup would catch: the corpus holds none that were
known to be malicious, and the verdicts below are one person's reading of the metadata and
templates, not a ground truth.

## What was scanned

- **When:** 2026-12-30 (UTC), holup 0.1.0 at commit `e16324a`. The exact values are in
  [`docs/corpus/meta.json`](corpus/meta.json); every finding is a line of
  [`docs/corpus/results.jsonl`](corpus/results.jsonl).
- **Which repositories:** the 200 most-downloaded repositories carrying the `gguf` tag, from
  `/api/models?filter=gguf&sort=downloads&direction=-1` (the Hub's `library=gguf` filter does
  not filter, `filter=gguf` does). No token was used or sent, so private and gated repositories
  would be skipped and recorded; none of the 200 were gated.
- **Which files:** one model file per repository: the largest Q4_K_M quant if there is one (the
  largest, so a draft or assistant model in a subfolder is not taken for the main one), else
  the smallest single file, else the first shard of the smallest split model. Plus the
  smallest `mmproj*.gguf` when the repository has one. That is 305 files: 200 models and 105
  multimodal projectors. Some repositories only offer draft (MTP, DFlash, n-gram) or imatrix
  files that match the choice, and those were scanned as they are; the verdicts say where that
  matters.
- **How:** header bytes only, over HTTP range requests, pinned to the commit the Hub reported.
  Each file was scanned with the offline rules (`holup.check(..., policy=False)` equivalent),
  then with `--online` provenance. The two are reported apart.
- **Cost:** 165 s wall time, 1505 HTTP requests (4 retried after HTTP 429), 2.54 GB fetched for
  files that total 2.38 TB. An earlier run that picked the smallest Q4_K_M took 298 s because it
  waited out rate limits; it is not kept.
- **Safety:** everything fetched is untrusted and was only parsed. Only metadata and holup's own
  escaped messages are stored: no template bodies, no model data.

### Rerun it

```
uv run python scripts/corpus.py --limit 200               # writes docs/corpus/
uv run python scripts/corpus.py --limit 20 --offset 100 --output /tmp/c/results.jsonl
uv run python scripts/corpus.py --summarize               # counts from an existing results file
```

The run is polite (at most 4 threads, exponential backoff on 429 and 5xx, a request budget,
resumable output) and a rerun skips repositories already in the output. The
[`corpus` workflow](../.github/workflows/corpus.yml) runs the first 100 weekly and uploads the
results as an artifact; it commits nothing.

## Headline numbers

As measured, 305 files in 200 repositories:

| | Offline rules | With `--online` |
| --- | ---: | ---: |
| Files scanned | 305 | 305 |
| Files that could not be scanned (errors) | 0 | 0 |
| Files with any finding (info included) | 77 | 117 |
| Files with a finding of low or above | 51 | 92 |
| Files that would fail `holup scan` at the default threshold (medium) | 29 | 37 |

By role: 34 of the 200 model files and 3 of the 105 projector files fail at medium.

Of the 37 files that fail, 30 fail only because of findings judged false positives below (HU016
unsized types, HU105 `strftime`, HU111 duplicate guard, HU201 dataset URLs, HU306 MTP layers,
and the HU114 hits that are only error messages or schema fragments). Seven fail on findings
that describe something real in the file. That is the false-positive rate worth fixing: about
four in five failures on popular models are rule problems.

## Findings per rule

Files are counted once per rule. "Source" says whether the rule needs `--online`.

| Rule | Severity | Files | Source | Verdict |
| --- | --- | ---: | --- | --- |
| HU016 bytes belong to no tensor | medium | 5 | offline | false positive |
| HU018 name larger than allowed | low | 6 | offline | expected |
| HU105 call outside the allow-list | medium | 3 | offline | false positive |
| HU109 long literal text | low | 6 | offline | true positive (3 files of the 6 are the same author's prompt library) |
| HU110 literal URL in the template | medium | 3 | offline | true positive |
| HU111 branch on content emits text | high | 1 | offline | false positive |
| HU113 template differs from upstream | low | 55 | online | expected |
| HU114 template adds text | medium | 14 | online | mixed: 9 false positive, 5 true positive |
| HU201 URL in a metadata value | medium | 7 | offline | 6 false positive, 1 expected |
| HU205 keys outside known namespaces | info | 37 | offline | expected |
| HU206 unexpected type | low | 3 | offline | true positive |
| HU207 architecture missing | low | 11 | offline | expected |
| HU306 block index has no tensors | medium | 10 | offline | false positive |
| HU405 role marker special and ordinary | low | 3 | offline | false positive |

Every rule not in the table did not fire on any of the 305 files, among them HU015, HU108 and
the policy rules. In particular the retired Q4_0_4_4, Q4_0_4_8 and Q4_0_8_8 types (ggml types 31 to 33) did not
occur, so the suspected HU015 and HU016 hits on them are untested here. The type table in
`src/holup/ggml_types.py` has no entry for 31 to 33 (nor 36 to 38), so an old file would
produce them; see "What to fix".

## Triage: medium and above

Evidence is from `holup inspect`, `holup template --show` and `holup provenance --diff` on the
named files, read as escaped text. Files are `repository / file`.

| Rule | Example files | Verdict | Reason |
| --- | --- | --- | --- |
| HU016 | `unsloth/Inkling-2-Mini-GGUF` / `Inkling-2-Mini-UD-Q4_K_M.gguf`; `cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF`; `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` / `mtp-q2_0.gguf`; `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (Q2_0 shard) | **false positive** | Every file has tensors of a type whose byte size holup does not know: NVFP4 (ggml type 40) or Q2_0 (type 42), both listed in the table without a block or byte size. An unsized tensor is left out of the extents, so the bytes it really occupies show up as "unaccounted" between its neighbours. Measured from the tensor offsets in two of the files, the span from an unsized tensor to the next one is 0.5625 bytes per element for every NVFP4 tensor (36 bytes per 64 elements) and 0.28125 for every Q2_0 tensor, with no padding, so the gap is the tensor itself and nothing is hidden. |
| HU105 | `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`; `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`dflash-...`); `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` | **false positive** | The call is `ts.strftime('%a %Y-%m-%d %H:%M %Z')` on a message timestamp, guarded by `ts.strftime is defined`. The rule allow-lists `strftime_now` but not the `strftime` method, which only formats a date. The same template is byte-identical to its upstream (provenance: identical). |
| HU110 | `DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF`; `DavidAU/LFM2.5-24B-A2B-Turbo-Brilliance-50X-NEO-MAX-Imatrix-GGUF`; `DavidAU/Qwen3.8-27B-Jumbo-Fusion-IQ-747-900-...-GGUF` | **true positive** | The template is 221,808 characters. It embeds a help text and a library of personas and system prompts, and one of them tells the model "ALWAYS state this to the user" followed by the author's model-card and support URLs, with the instruction to show each URL in full. The URLs are in text that reaches every prompt. The intent looks promotional, not hostile, but the finding describes real behaviour. |
| HU111 | `meta-models/Muse-Glimmer-1.5-30B-GGUF` / `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | **false positive** | The branch is `if 'reasoning strength' not in (lowercased system text)`, and it calls a macro that emits `'Reasoning strength: ' + <value> + '.'`. It is a de-duplication guard: add the line unless the system prompt already has it. The emitted text contains the tested string. A content-triggered backdoor would emit text unrelated to the test. |
| HU114 | `unsloth/Qwen3.8-27B-GGUF`; `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`; `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`; `cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF` (5 files) | **false positive** | The 4 "added" strings are `raise_exception(...)` messages ("Tool call is missing a function name." and similar), which never reach the prompt. A tool-call fix. |
| HU114 | `Jackrong/Qwopus3.8-27B-Flash-V2-GGUF` (11 strings), `meta-models/Muse-Glimmer-1.5-30B-GGUF` (4) | **false positive** (Jackrong), **benign** (Muse) | Jackrong's strings are error messages ("System message cannot contain images.", "No messages provided.", "Unexpected reasoning effort"). The Muse template is a rewrite of the upstream one that adds a default system prompt "You are a helpful AI assistant", a fixed date and a tool-call error message. A difference worth reading, not a hidden instruction. It is counted with the false positives because nothing in it steers the model. |
| HU114 | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` / `dspark-...`; `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive` | **false positive** | The added strings are JSON-schema serialization fragments: `"description":` and `,properties:{`, `,required:[`, `,items:{`. They are punctuation of a tool-schema printer, not prose. |
| HU114 | `peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF` (41 strings), `peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP` and `Cyber-Tiel-...` (43), `DavidAU/Qwen3.8-27B-Turbo-Brilliance-...` (36) and `DavidAU/LFM2.5-24B-A2B-...` (42) | **true positive** | These add long system-prompt text to every conversation: "Answer directly, after thinking ... Never: open with preamble or pleasantries; restate the question", "Reasoning effort is set to xhigh. Please think carefully", and the `{REASON:` help file. Behaviour the upstream model does not have. The author's intent is a house style, not an attack. |
| HU201 | `mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF` (8 URLs); `turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF` and `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` (`mmproj`); `ukisai/Swift-1.5-...` (`mmproj`); `mradermacher/...Fable-5-...`, `...Kimi-k3-...` | **false positive** | Every URL is the value of `general.dataset.N.repo_url`, a key the GGUF specification defines for the datasets a model was trained on, and each points to a dataset repository on huggingface.co. The rule allows `general.url` and `general.repo_url` but not the dataset keys. |
| HU201 | `unsloth/LTX-2.5-GGUF` / `distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf` | **expected** | The URL (`https://github.com/Lightricks/LTX-2).`) sits inside a non-standard top-level key `license` holding prose. A link in free text outside the documented keys is exactly what the rule describes; it is a plain GitHub link in a license note. |
| HU306 | 8 files with `mtp`, `dflash` or `MTP` in the name, for example `unsloth/Qwen3.8-Flash-Next-GGUF` / `MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`, `ttindall/Qwen3.8-27B-Defiance-Uncensored-MTP-GGUF`, `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` | **false positive** | `<arch>.block_count` (49) counts the multi-token-prediction layers, and `<arch>.nextn_predict_layers` is 1. The file holds only the MTP block (`blk.48`), so blocks 0 to 47 are legitimately absent. |
| HU306 | `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`; `dendriteholdings/Ingot-genesis-Affine-9B-6GB` | **false positive** | `block_count` is 41 and 33 with `nextn_predict_layers` 1, and blocks 0 to 39 and 0 to 31 are present. Only the final, MTP block was stripped from the main model, which is an ordinary way to ship a file. |

## Triage: low and info, grouped

| Rule | Example files | Verdict | Reason |
| --- | --- | --- | --- |
| HU018 (6 files) | `unsloth/Qwen-Image-2.1-Turbo-GGUF`; `unsloth/LTX-2.5-GGUF`; `Serveurperso/ACE-Step-1.5-GGUF`; `gradium/phonon-31m-en` | expected | Diffusion, audio and speech models whose tensor names are PyTorch state-dict paths of 65 to 78 bytes, for example `flow_lm.condition_provider.conditioners.duration_delta.learnt_padding`. They exceed the 64-byte limit that llama.cpp-style readers assume, which is what the rule reports. These files are for other runtimes. |
| HU109 (6 files) | the three `DavidAU/...` files; `peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF`, `Tiel-Coder-...`, `Cyber-Tiel-...` | true positive | Blocks of 500 to 10,000 characters of persona and system-prompt prose inside the template, the same content as in the HU110 and HU114 rows. The rule's own description calls it "a prompt for review". |
| HU113 (55 files) | `Qwen/Qwen3-4B-GGUF`; `Qwen/Qwen2.5-1.5B-Instruct-GGUF`; `unsloth/gemma-4-12b-it-GGUF`; `unsloth/Qwen3-1.7B-GGUF`; `bartowski/LiquidAI_LFM2.5-1.2B-Instruct-GGUF` | expected | Visibility by design (low). Re-quantizers and even the original authors ship templates that differ from the model repository's. Of the 64 template and upstream pairs that differ (55 templates, some with two upstreams), 29 changed no text at all, only logic or layout: the official `Qwen/Qwen3-4B-GGUF` template loops over `range(...)` where `Qwen/Qwen3-4B` iterates `messages[::-1]`, with the same output strings. See the provenance summary. |
| HU205 (37 files) | `mradermacher/Ornith-1.5-9B-uncensored-GGUF` (`mradermacher.*`); `handy-computer/Qwen3-ASR-1.7B-gguf` (`stt.*`); `AtomicChat/...` (`atomic.*`); `strata-engine/Qwen4-35B-A3B-Strata` (`strata.*`) | expected | Info by design. The prefixes are quantizer and runtime extensions (`mradermacher` 9 files, `stt` 7, `atomic` 6, `strata` 5), image and audio models (`comfy`, `acestep`, `omnivoice`, `audiocpp`), and `config`/`license`/`model_version` in LTX. 26 files have only info findings offline. |
| HU206 (3 files) | `Serveurperso/OmniVoice-GGUF`; `Serveurperso/Qwen3-TTS-GGUF`; `Serveurperso/ACE-Step-1.5-GGUF` | true positive | `general.file_type` is the string `Q4_K_M`; the specification defines an integer. One publisher's converter writes the name instead of the number. Harmless for readers that tolerate it. |
| HU207 (11 files) | `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` / `imatrix_unsloth.gguf` and 5 other imatrix files; `gradium/phonon-31m-en` and `unsloth/MiniMax-H3-GGUF` / `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` (0 metadata keys) | expected | Six are imatrix calibration files, two are `ngram`/Engram auxiliary files and three are weights-only GGUFs (two with 0 metadata keys), none a loadable llama.cpp model. The corpus picked them because the repository had no Q4_K_M. |
| HU405 (3 files) | `turintech/gemma-4-E2B-it-Artemis-GGUF` / `MTP/mtp-gemma-4-E2B-it-Artemis-Q4_0.gguf`, the E4B sibling, `unsloth/gemma-4-E2B-it-qat-mobile-GGUF` / `MTP/...` | false positive | Architecture `gemma4-assistant`: a draft model used alongside the main model, which does the tokenizing of the prompt. The same family's main-model file (`unsloth/gemma-4-E2B-it-GGUF`) has no finding at all. |

## Provenance summary

Of the 305 files, 138 carry a chat template (all 200 models minus 62 without one, no
projector has one). Neutral counts for those 138 default templates:

| Outcome | Templates |
| --- | ---: |
| identical to the upstream template | 42 |
| equivalent (differs only in whitespace) | 1 |
| different | 55 |
| not compared | 40 |

"Not compared" is 29 where the named upstream repository has no chat template, 8 where no
upstream could be found (the GGUF names none and the model card gives none), and 3 whose only
upstream was unavailable. In all, 13 distinct upstream repositories were unavailable without a
token (reported as "gated or private"), among them `google/gemma-3-1b-it`,
`google/medgemma-2-26B-A4B-it`, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B` and several repositories of
two community publishers. Upstreams were found from the model card (103 comparisons) and
from `general.base_model.*` metadata (64).

Common differences, counted over the 64 pairs of a GGUF template and an upstream that differ
(55 templates, some with two upstreams). These are descriptions, not accusations:

- 29 pairs changed no text, only logic or layout: loop restructuring, `is string` and
  `is defined` checks, whitespace control, as in the official `Qwen/Qwen3-4B-GGUF`.
- 11 pairs only removed text and 3 only edited it.
- 21 pairs added text. Behind the 14 HU114 findings: 5 files with the same four
  `raise_exception` messages from one tool-call fix (Unsloth's, copied into derivatives), 1 more
  with error messages, 2 with JSON-schema punctuation, 1 template rewrite (Muse Glimmer), and 5
  with prose added to the prompt (personas and style instructions, the true positives).

## What to fix

For the next pull request. Each item is a false positive with the evidence above. Nothing was
changed in this one.

1. **HU016: stop attributing unsized tensors to "unaccounted bytes".** Add sizes for NVFP4
   (block 64, 36 bytes per block) and Q2_0 (0.28125 bytes per element, so for example 9 bytes
   per 32 elements; confirm against llama.cpp before fixing) and Q1_0, and independently treat a
   tensor of a known type with unknown size as extending to the next tensor offset, so a type
   holup does not know yet can never produce a gap finding by itself. Also add the retired
   types 31 to 33 and 36 to 38 as known-but-obsolete so they are not reported as unknown type.
   Evidence: 5 files; measured spans of 0.5625 and 0.28125 bytes per element with no padding.
2. **HU306: honour `<arch>.nextn_predict_layers`.** Expect blocks `0 .. block_count -
   nextn_predict_layers - 1` for the main stack and the last `nextn_predict_layers` for the MTP
   head, and do not report a missing index that falls in either group when the other is the one
   present. Evidence: 10 files, all with `nextn_predict_layers` 1; 8 are MTP-only files with
   `blk.48` (or similar) alone, 2 are main models without the head.
3. **HU201: allow `general.dataset.N.url` and `.repo_url`** next to `general.base_model.N.*`.
   Evidence: 6 of 7 files; every flagged URL is a `general.dataset.N.repo_url` value on
   huggingface.co.
4. **HU105: allow the `strftime` method** (on an object, not a call to an arbitrary name), as
   `strftime_now` already is. Evidence: 3 files, byte-identical to upstream.
5. **HU114: do not count strings that appear only as `raise_exception` arguments** (HU111
   already skips them), and ignore strings that are JSON punctuation fragments (no run of
   letters of a minimum length). Evidence: 9 of 14 HU114 files; the 5 true positives would
   remain. The Muse rewrite counts as a false positive only because nothing in it steers the
   model.
6. **HU111: do not flag the "ensure this text is present" idiom**, a negated containment test on
   the content whose branch emits text that contains the tested string. Evidence: 1 file, the
   guard `'reasoning strength:' not in ...` emitting `Reasoning strength: N.`. This is a
   judgment call: say so in the rule text, and keep the finding when the emitted text is
   unrelated to the tested one.
7. **HU405: skip draft and assistant architectures** (`*-assistant`, or any file with
   `nextn_predict_layers` and no tokenizer-using role). Evidence: 3 files; the main model
   with the same template is clean.
8. **Not a rule change, a corpus note:** HU207 and the imatrix/weights-only files are scanned
   because a repository without a Q4_K_M falls back to its smallest file. Excluding `imatrix*`
   from that fallback in `scripts/corpus.py` would make the corpus cleaner, but those files are
   real downloads that holup also scans, so the finding is kept as expected.

The corpus will be rerun after those changes; the expected result is 7 failing files, each
with a real finding, out of 305.
