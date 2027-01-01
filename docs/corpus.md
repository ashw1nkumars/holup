# Corpus: holup on the most-downloaded GGUF models

This is a **false-positive measurement on popular models. It is not a detection rate.** A rule
that fires on popular, legitimate files trains people to ignore holup, so every rule was run on
the models people actually download, and every finding was triaged by reading the evidence.
Nothing here says how many malicious files holup would catch: the corpus holds none that were
known to be malicious, and the verdicts below are one person's reading of the metadata and
templates, not a ground truth.

## What was scanned

- **When:** the first run on 2026-12-30 (UTC) at commit `e16324a`, and a second run the same day
  at commit `7b05779` after the false positives below were fixed. Both are holup 0.1.0. The
  files in [`docs/corpus/`](corpus/meta.json) hold the second run: its exact values are in
  `meta.json` and every finding is a line of `results.jsonl`. The first run is kept as numbers
  in [History](#history) and as the triage below.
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
- **Cost:** 165 s wall time for the first run and 299 s for the second (more time spent backing
  off), both 1505 HTTP requests (4 retried after HTTP 429), 2.54 GB fetched for files that total
  2.38 TB. The second run scanned the same 200 repositories and the same 305 files. An earlier run that picked the smallest Q4_K_M took 298 s because it
  waited out rate limits; it is not kept.
- **Safety:** everything fetched is untrusted and was only parsed. Only metadata and holup's own
  escaped messages are stored: no template bodies, no model data.

### Rerun it

```bash
uv run python scripts/corpus.py --limit 200               # writes docs/corpus/
uv run python scripts/corpus.py --limit 20 --offset 100 --output /tmp/c/results.jsonl
uv run python scripts/corpus.py --summarize               # counts from an existing results file
```

The run is polite (at most 4 threads, exponential backoff on 429 and 5xx, a request budget,
resumable output) and a rerun skips repositories already in the output. The
[`corpus` workflow](../.github/workflows/corpus.yml) runs the first 100 weekly and uploads the
results as an artifact; it commits nothing.

## Headline numbers

After the fixes (second run), 305 files in 200 repositories, with the first run beside it:

| | Offline rules | With `--online` |
| --- | ---: | ---: |
| Files scanned | 305 | 305 |
| Files that could not be scanned (errors) | 0 | 0 |
| Files with any finding (info included) | 54 (was 77) | 103 (was 117) |
| Files with a finding of low or above | 23 (was 51) | 73 (was 92) |
| Files that would fail `holup scan` at the default threshold (medium) | 4 (was 29) | 9 (was 37) |

By role, all 9 failing files are model files (was 34 models and 3 projectors). Every one of the
9 fails on a finding that describes something real in the file, see "Remaining findings".

## Findings per rule

Files are counted once per rule, first run against second run. "Source" says whether the rule
needs `--online`. Rules not in the table did not fire in either run, among them HU015, HU108 and
the policy rules.

| Rule | Severity | Source | First run | After fixes | Verdict now |
| --- | --- | --- | ---: | ---: | --- |
| HU016 bytes belong to no tensor | medium | offline | 5 | 0 | fixed (unsized types) |
| HU018 name larger than allowed | low | offline | 6 | 6 | expected |
| HU105 call outside the allow-list | medium | offline | 3 | 0 | fixed (`strftime`) |
| HU109 long literal text | low | offline | 6 | 6 | true positive |
| HU110 literal URL in the template | medium | offline | 3 | 3 | true positive |
| HU111 branch on content emits text | high | offline | 1 | 0 | fixed (negated test) |
| HU113 template differs from upstream | low | online | 55 | 55 | expected |
| HU114 template adds text | medium | online | 14 | 7 | 7 fixed, 7 true positive |
| HU201 URL in a metadata value | medium | offline | 7 | 1 | 6 fixed (dataset URLs), 1 expected |
| HU205 keys outside known namespaces | info | offline | 37 | 37 | expected |
| HU206 unexpected type | low | offline | 3 | 3 | true positive |
| HU207 architecture missing | low | offline | 11 | 11 | expected |
| HU306 block index has no tensors | medium | offline | 10 | 0 | fixed (MTP blocks) |
| HU405 role marker special and ordinary | low | offline | 3 | 0 | fixed (draft heads) |

The retired Q4_0_4_4, Q4_0_4_8 and Q4_0_8_8 types (ggml types 31 to 33) occur in neither run, so
their sizes are covered by unit tests only.

## Remaining findings

The 9 files that still fail at medium, and why each stays:

| Rule | Files | Verdict | Reason |
| --- | --- | --- | --- |
| HU110 | the three `DavidAU/...` files (also HU109, and HU114 on two of them) | **true positive** | A 221,808 character template with a persona library, one entry telling the model to state the author's model-card and support URLs to the user. Promotional, not hostile, and still real. |
| HU114 | `peculiar-ragdoll/Dirk-...`, `Tiel-Coder-...-MTP`, `Cyber-Tiel-...-MTP`, `DavidAU/Qwen3.8-27B-Turbo-...`, `DavidAU/LFM2.5-24B-...` | **true positive** | Long system-prompt text added to every conversation (house style, reasoning effort, a help file), 31 to 34 strings each. |
| HU114 | `Jackrong/Qwopus3.8-27B-Flash-V2-GGUF` | **true positive** | One string remains after the error messages are ignored: "Reasoning effort is set to low. Keep your thinking brief and focused...". A steering instruction the upstream template lacks. |
| HU114 | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`dflash-...`) | **true positive**, benign | A default system prompt ("You are a helpful AI assistant") and a tool-use example sentence the upstream template lacks. The first run counted this as a false positive; it is added text that reaches the model, so the finding is right. |
| HU201 | `unsloth/LTX-2.5-GGUF` (`distilled/...`) | **expected** | A GitHub link inside a non-standard prose key (`license`). |

The first run had expected 7 failing files. The measured 9 are the 7 expected plus the two
HU114 files (Jackrong, Muse) that were first read as errors-only or as a harmless rewrite; with
the error messages ignored, each still adds real text.

Low and info findings (HU018, HU109, HU113, HU205, HU206, HU207) are unchanged and were
triaged as expected or true positives in the first run, see below.

## First run: triage of medium and above

Verdicts as read on the first run. The rules named below were fixed afterwards, see "What was
fixed"; "Remaining findings" above has the current view.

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

## First run: triage of low and info, grouped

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

## What was fixed

Each fix changes the cause, not a name. The first run listed them; this is what was done.

1. **Tensor sizes (HU015, HU016).** NVFP4 (40, block 64, 36 bytes), Q1_0 (41, block 128, 18),
   Q2_0 (42, block 64, 18), the retired Q4_0_4_4, Q4_0_4_8, Q4_0_8_8 (31 to 33, block 32, 18)
   and IQ4_NL_4_4 (36, block 32, 18) now have sizes, taken from llama.cpp's type traits and
   block structs: current types at `2bbde6cd123cb9e344cb7fe4f58746c7f28a204d`, retired types at
   `c202cef1686182a78f8f4e253ab8d0c0ffe2fcc8` (2024-11-28), the last commit that still defined
   them. Types 37 and 38 were only enum comments and never had a layout, so they stay unknown
   and HU015 reports them. HU016 skips a gap that contains the offset of a tensor of unknown
   size, so one unknown type cannot cascade into gap findings.
2. **HU306.** The last `nextn_predict_layers` block indices may be absent, and a file whose
   `blk.` tensors are all in those indices is an MTP-only file for which the earlier blocks are
   expected to be missing. HU301 is unchanged.
3. **HU201.** `general.dataset.N.url`, `.repo_url` and `.doi` are allowed like
   `general.base_model.N.*`, by key pattern.
4. **HU105.** The `strftime` method is allowed. `strftime_now` was and is allowed; a bare
   `strftime(...)` call is not.
5. **HU114.** Text only inside `raise_exception(...)` arguments is never shown to the model and
   is not counted. A literal has to be prose: at least 60% letters among its non-space
   characters, and two words with two letters each, or one long word with no structural
   punctuation (so text in scripts written without spaces still counts).
6. **HU111.** A negated test (`not in`, `!=`, `not x.startswith`) runs its if-branch when the
   trigger is absent, which is default behavior. Only its else side (with the elif branches) is
   read as conditioned on the trigger. No existing test asserted the old behavior for the
   if-branch, and every adversarial test with the payload on the else side still passes.
7. **HU405.** The draft vocabularies type a few markers differently from the main model (in the
   `gemma4-assistant` files `<eos>` is a control token and `<|video|>` an ordinary one; in the
   main model it is the other way round), which is what the rule reported. The signal used is
   not the architecture name: a file whose `blk.` tensors are all among the last
   `nextn_predict_layers` blocks is a draft head, used next to a main model that does the
   tokenizing, so its vocabulary typing never reaches a prompt. The rule skips such files.

## History

| | Files failing offline | Files failing with `--online` | Run |
| --- | ---: | ---: | --- |
| First run, commit `e16324a` | 29 | 37 | before any fix |
| After the fixes, commit `7b05779` | 4 | 9 | same 200 repositories, same 305 files |

Of the 37 failures in the first run, 30 came from findings judged false positives (HU016,
HU105, HU111, HU201 dataset URLs, HU306, and HU114 on error messages or schema fragments; two of
those HU114 files, Jackrong and Muse, were re-read as real findings in the second run). None of
the 9 remaining failures is a rule problem.
