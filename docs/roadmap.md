# Roadmap

Twenty-five features that would make holup the tool people reach for before they load, ship or
host a GGUF model, ranked. The top ten are built (pull requests #15 to #26); the rest are
recorded here so the reasoning is not lost.

Written in December 2026 from what was known about the field at the time; it was not checked
against a fresh market survey. Revisit the ranking before starting anything below the top ten.

## Who it is for

- People who download GGUF files for llama.cpp, Ollama, LM Studio and similar runtimes and want to
  know what they are about to load.
- Platform teams that host or mirror models and need a gate in CI or in their registry.
- Security and compliance teams that have to account for third-party models: where a file came
  from, what changed on the way, and what it contains.
- Publishers and re-quantizers who want to check their own uploads.

## Where holup fits

General-purpose model scanners concentrate on serialization formats that can execute code on
load, such as pickle. Hub-side scanning covers files after they are uploaded. Supply-chain
standards (CycloneDX ML-BOM, the SPDX 3.0 AI profile, OpenSSF model signing) describe and sign
models but do not inspect GGUF structure or chat templates. GGUF has its own risks: parser
memory-safety bugs driven by malformed headers, and chat templates that can inject text into
every prompt. That is the gap holup fills, offline and without executing anything, and the list
below widens it.

## How the ranking works

Each feature is scored on how much it helps the people above (impact), how few tools already do
it for GGUF (rarity), and how much work it is (effort: S, M or L). Impact and rarity count for
more than effort. Features that make holup usable where people already are (before a download, in
a browser, in a model store) rank high, because a scanner nobody runs protects nobody.

## Ranking

| Rank | Feature | Area | Impact | Rarity | Effort | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Scan before you download | Reach | High | High | M | Done, #15 |
| 2 | Chat-template provenance | Detection | High | High | M | Done, #16 |
| 3 | In-browser scanner | Reach | High | High | M | Done, #26 |
| 4 | Policy as code | Workflow | High | Medium | M | Done, #22 |
| 5 | `holup diff` | Supply chain | High | High | M | Done, #17 |
| 6 | Consistency and tokenizer rules | Detection | High | High | M | Done, #18 |
| 7 | AI-BOM and hash verification | Supply chain | High | Medium | M | Done, #21 |
| 8 | Local model stores | Reach | High | High | M | Done, #20 |
| 9 | Pre-load guard and Python API | Reach | Medium | High | S | Done, #23 |
| 10 | Template dataflow analysis | Detection | Medium | High | M | Done, #19 |
| 11 | Signature verification | Supply chain | High | Medium | L | Later |
| 12 | Deep weight checks | Detection | Medium | High | L | Later |
| 13 | Template fingerprints | Supply chain | Medium | High | M | Later |
| 14 | Remediation (`holup sanitize`) | Workflow | Medium | High | M | Later |
| 15 | Baselines and annotated suppressions | Workflow | Medium | Medium | S | Later |
| 16 | Runtime compatibility | Detection | Medium | High | M | Later |
| 17 | Model card and license cross-check | Supply chain | Medium | Medium | M | Later |
| 18 | Lineage report | Supply chain | Medium | Medium | M | Later |
| 19 | Adapters and projectors | Detection | Medium | Medium | M | Later |
| 20 | Embedded payload carving | Detection | Medium | Medium | M | Later |
| 21 | More report formats | Workflow | Medium | Low | S | Later |
| 22 | Hub watch | Reach | Medium | Medium | M | Later |
| 23 | Safetensors headers | Detection | Medium | Medium | L | Later |
| 24 | Known-bad intelligence | Supply chain | Medium | Medium | L | Later |
| 25 | Server mode | Workflow | Low | Low | M | Later |

Alongside the top ten, two pieces of quality work: a scan of the most-downloaded GGUF models on
Hugging Face with every finding triaged (#24), and the false-positive fixes that triage calls for
(#25). A rule that fires on popular, legitimate models trains people to ignore it.

## Details

1. **Scan before you download.** `holup scan https://...` and
   `hf://ORG/REPO[@REV][/PATH-OR-GLOB]` read only the start of a file with HTTP range requests,
   about 11 MB of a 7.5 GB model, so a file can be checked before anyone pays for the download.
   Hugging Face tokens are sent only to the Hugging Face host.
2. **Chat-template provenance.** Fetch the template of the model a GGUF claims to come from
   (`general.base_model.*`, the repository's model card, or `--upstream`) and compare: identical,
   whitespace-only differences, or different, with a diff and a list of literal text the GGUF
   adds. Re-quantizers do patch templates legitimately; added literal prose is what deserves a
   look.
3. **In-browser scanner.** The site runs the real Python scanner in the page (Pyodide). Drop a
   `.gguf` file or paste a Hugging Face URL; only the header is read and nothing is uploaded.
   Lowers the bar from "install a CLI" to "open a page".
4. **Policy as code.** A `holup.toml` that sets allowed licenses, architectures and quantizers, a
   maximum size, required provenance, and severity overrides, so a team encodes its rules once and
   CI enforces them.
5. **`holup diff`.** Compare two files, local or remote, without downloading them: header,
   metadata, chat templates, tokenizer special tokens and the tensor table, with
   `--ignore-quantization` to compare quants of one model. The everyday question is "what did this
   re-upload change?"
6. **Consistency and tokenizer rules.** Check the architecture numbers against the tensor table
   (layer count against `blk.N` tensors, embedding width against `token_embd`, token count against
   embedding rows, head counts that do not divide); mismatches drive out-of-bounds reads in
   loaders that trust the header. Check the tokenizer: special-token ids out of range, an
   end-of-sequence token that is an ordinary word, invisible characters in special tokens,
   duplicate special tokens, and template role markers that are not special tokens.
7. **AI-BOM and hash verification.** `holup bom` writes a CycloneDX ML-BOM (model, license, base
   model, quantization, hashes). `holup verify` checks a local file's SHA-256 against the hash
   Hugging Face publishes for it.
8. **Local model stores.** Find and scan the models people already have: Ollama blobs (named via
   their manifests, since the files have no extension), LM Studio folders and the Hugging Face
   cache, reported under the real model names. Ollama's own template and system-prompt layers get
   the same text checks.
9. **Pre-load guard and Python API.** `holup guard -- llama-server -m model.gguf` scans first and
   refuses to start the command when findings reach the threshold. A small documented API
   (`holup.check(path)`) lets loaders and registries call holup directly.
10. **Template dataflow analysis.** Follow message content through `set`, namespaces and macros so
    a trigger check assembled indirectly is still found. Closes the evasion gap the README admits
    to, and leans on the corpus to keep false positives down.
11. **Signature verification.** Verify OpenSSF model-signing signatures and show who signed a
    file. As an optional extra, so the core keeps a single dependency.
12. **Deep weight checks.** Opt in to reading tensor data to find NaN or infinite values, all-zero
    tensors and broken quantization scales. Catches broken quants, which are common, and crude
    tampering.
13. **Template fingerprints.** Recognize official template families and versions offline, so
    provenance has an answer even without network access.
14. **Remediation.** `holup sanitize` writes a cleaned copy: unclaimed trailing bytes removed,
    invisible characters stripped from metadata, the upstream chat template restored. The original
    is never modified.
15. **Baselines and annotated suppressions.** Fail only on new findings against a baseline, and
    give each suppression a reason, an owner and an expiry date.
16. **Runtime compatibility.** Flag template features that llama.cpp's template engine or Ollama
    do not support, and architectures a given runtime cannot load, so a file that will render
    differently or fail at load time is caught early.
17. **Model card and license cross-check.** Compare what the GGUF metadata claims (license, base
    model, name) with the upstream model card and flag mismatches, which matter for compliance
    documentation.
18. **Lineage report.** Walk the base-model chain from a quant back through fine-tunes to the
    original release, with licenses at each step.
19. **Adapters and projectors.** First-class support for LoRA adapter GGUFs (checked against the
    base architecture they target) and multimodal projector files.
20. **Embedded payload carving.** Identify blobs hidden in metadata or in unclaimed bytes
    (archive, executable, pickle, script), report type and entropy, and optionally extract them
    for analysis without running them.
21. **More report formats.** GitLab SAST, JUnit XML, a Markdown summary for pull requests and JSON
    Lines, next to the existing text, JSON and SARIF.
22. **Hub watch.** Re-scan a list of repositories or a whole organization when new commits land,
    and report through SARIF, a webhook or an issue. For teams that mirror models.
23. **Safetensors headers.** Apply the same structural discipline to safetensors: header size,
    dtype and shape against offsets, overlaps and metadata strings. Widens holup beyond GGUF
    without executing anything.
24. **Known-bad intelligence.** A curated feed of hashes and template fingerprints of malicious or
    retracted files, checked offline.
25. **Server mode.** `holup serve` exposes scanning over HTTP for registries and upload pipelines,
    packaged as a container image.

## Not planned

- Rendering chat templates to see what they do. holup's promise is that templates are parsed,
  never evaluated, and that stays.
- Claims about detection rates without measurements behind them.
