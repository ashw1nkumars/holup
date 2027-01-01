# Roadmap

Twenty-five features that would make holup the tool people reach for before they load, ship or
host a GGUF model, ranked. All twenty-five are built. The top ten shipped in 0.2.0 (pull requests
#15 to #26). A market check at the end of December 2026 re-ranked the rest; the five it put first
shipped in 0.3.0 (#32 to #36), and ranks 16 to 25 followed (#40 to #50). The list stays as the
record of why each one was built and in what order.

The first ranking was written from what was known at the time. The market check below replaced it
from rank 11 on. Its sources are listed; some are secondary reports that were not independently
verified, so treat the threat details as reported, not confirmed.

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

## Market check (December 2026)

What other tools do, as far as their public documentation shows:

| Tool | What it checks | GGUF |
| --- | --- | --- |
| gguf-radar | Bytes after the last tensor, template poisoning patterns, template comparison with upstream, a sanitize command | Yes, its focus |
| promptfoo ModelAudit | GGUF header and tensor-table checks, embedded archives, Jinja template injection, CycloneDX output | Yes |
| JFrog (also behind Hugging Face's scanner) | Code execution on load for many formats | Listed, details not published |
| Hugging Face ClamAV scan | Generic malware signatures on each commit | Files under 2 GB only |
| ModelScan, picklescan, fickling | Pickle-family formats | No GGUF support found |
| OpenSSF model signing | Signs and verifies file hashes | Format-agnostic |
| gguf-parser-go | Memory estimates and model type | Reads GGUF, not a scanner |

What changed the ranking:

- A report from November 2026 describes malicious GGUF files on Hugging Face that hid a Windows
  executable after the last tensor, where runtimes never read, paired with a chat template telling
  the user or an agent to run a command that extracts it. Payload carving moved from rank 20 to
  11, and template rules for agent-directed commands were added.
- Research on trigger-conditioned instructions in chat templates (arXiv 2602.04653 and
  2602.05401) and a public proof of concept that claims to evade another scanner's template check argued
  for hardening the template rules against string assembly tricks, with an evasion test set.
- gguf-radar already offers template comparison and sanitizing, so those are no longer rare.
  Sanitize stayed high because a finding without a fix is half a feature.
- GGUF parsers in llama.cpp and Ollama keep getting CVEs, which makes a runtime-version warning
  in `guard` worth adding to runtime compatibility.

What no tool in the list was found to do: template dataflow analysis, header-only remote scans
with range requests, `diff`, consistency and tokenizer rules, local model stores with digest
checks, a pre-load guard, a policy file, and in-browser scanning.

Sources (read December 2026):

- https://github.com/Root0ne/gguf-radar
- https://www.promptfoo.dev/docs/model-audit/scanners/
- https://docs.jfrog.com/security/docs/detect-malicious-ai-models
- https://huggingface.co/docs/hub/security-malware
- https://github.com/sigstore/model-transparency
- https://github.com/gpustack/gguf-parser-go
- https://letsdatascience.com/news/scan-finds-five-malicious-gguf-models-on-hugging-face-d8fb12c9
- https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html
- https://arxiv.org/abs/2602.04653
- https://arxiv.org/abs/2602.05401
- https://nvd.nist.gov/vuln/detail/CVE-2025-53630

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
| 11 | Embedded payload carving | Detection | High | High | M | Done, #34 |
| 12 | Agent-command template rules and evasion set | Detection | High | High | M | Done, #36 |
| 13 | Remediation (`holup sanitize`) | Workflow | High | Medium | M | Done, #33 |
| 14 | Template fingerprints and known-bad list | Supply chain | Medium | High | M | Done, #35 |
| 15 | Baselines and annotated suppressions | Workflow | Medium | Medium | S | Done, #32 |
| 16 | Runtime compatibility and parser-CVE warnings | Detection | Medium | High | M | Done, #41 |
| 17 | Signature verification | Supply chain | Medium | Medium | L | Done, #42 |
| 18 | More report formats, SPDX 3 AI included | Workflow | Medium | Low | S | Done, #40 |
| 19 | Adapters and projectors | Detection | Medium | Medium | M | Done, #44 |
| 20 | Model card and license cross-check | Supply chain | Medium | Medium | M | Done, #43 |
| 21 | Hub watch | Reach | Medium | Medium | M | Done, #49 |
| 22 | Deep weight checks | Detection | Medium | High | L | Done, #48 |
| 23 | Lineage report | Supply chain | Medium | Medium | M | Done, #50 |
| 24 | Safetensors headers | Detection | Low | Low | L | Done, #47 |
| 25 | Server mode | Workflow | Low | Low | M | Done, #46 |

Alongside the top ten, two pieces of quality work: a scan of the most-downloaded GGUF models on
Hugging Face with every finding triaged (#24), and the false-positive fixes that triage calls for
(#25). A rule that fires on popular, legitimate models trains people to ignore it.

Testing against real installs after 0.2.0 found and fixed more: the Hugging Face cache layout that
huggingface_hub 2.x writes and the one recent llama.cpp writes (#31), tokens saved by
`hf auth login` and the Hub's reasons for 401 and 403 (#30), and Windows support, now in CI on
Linux and Windows (#29).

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
    a trigger check assembled indirectly is still found. Closes the evasion gap the limitations page admits
    to, and leans on the corpus to keep false positives down.
11. **Embedded payload carving.** Identify what the bytes no tensor claims actually are
    (executables, archives, compressed streams, scripts, pickles, base64 of any of these, or
    unexplained high-entropy data), with offset, size, entropy and SHA-256. Remote scans fetch the
    unclaimed tail with a bounded range request, and `holup carve` writes each region to an inert
    file for analysis. Built in #34 (rules HU701 to HU706).
12. **Agent-command template rules and evasion set.** Flag template text that tells a user or an
    agent to download and run code, read bytes out of the model file, open a reverse shell, or
    leak the conversation through a URL, after folding string assembly (concatenation, joins,
    filters, macros, escapes, encodings). An evasion set of 77 templates documents what is caught
    and the four known gaps. Built in #36 (rules HU115 to HU119).
13. **Remediation.** `holup sanitize` writes a cleaned copy: unclaimed trailing bytes removed,
    invisible characters stripped from metadata and templates, optionally gaps closed and the
    upstream chat template restored. The original is never modified and tensor data is copied
    byte for byte. Built in #33.
14. **Template fingerprints and known-bad list.** Recognize official template families and
    versions offline from a database built from official repositories, so provenance works
    without network access, and match file, template and region hashes against a known-bad list
    the user supplies. No real indicators ship until they are verified. Built in #35 (rules HU801
    to HU803).
15. **Baselines and annotated suppressions.** Fail only on new findings against a baseline, and
    give each suppression a reason, an owner and an expiry date. Built in #32 (rule HU609).
16. **Runtime compatibility and parser-CVE warnings.** Flag template features that llama.cpp's
    template engine or Ollama do not support, and architectures a given runtime cannot load. Have
    `guard` warn when the installed llama.cpp or Ollama version has a known GGUF parser CVE, from a
    table checked against NVD. Built in #41 (rules HU901 to HU906).
17. **Signature verification.** Verify OpenSSF model-signing signatures and show who signed a
    file. As an optional extra, so the core keeps a single dependency. It was ranked low because no
    evidence was found that GGUF publishers sign. A check of the top GGUF repositories of 14 popular
    Hugging Face accounts in December 2026 found one that does: `ibm-granite` ships a `.sig` per GGUF
    file (a certificate signature) or a `model.sig` for the repository (a Sigstore signature from
    `Granite-sign@ibm.com`), and the other 13 ship none. Built in #42 (rules HU811 to HU817): `holup
    verify-signature`, a scan check for `NAME.sig` and `model.sig`, and a `[policy.signature]` table.
18. **More report formats.** GitLab SAST, JUnit XML, a Markdown summary for pull requests, JSON
    Lines, and an SPDX 3 AI-profile document next to the CycloneDX ML-BOM. Built in #40.
19. **Adapters and projectors.** First-class support for LoRA adapter GGUFs (checked against the
    base architecture they target) and multimodal projector files, alone and paired with their
    base model on the scan or guard command line. Built in #44 (rules HU311 to HU325).
20. **Model card and license cross-check.** Compare what the GGUF metadata claims (license, base
    model, name) with the upstream model card and flag mismatches, which matter for compliance
    documentation. Built in #43 (rules HU209 to HU215).
21. **Hub watch.** Re-scan a list of repositories or a whole organization when new commits land,
    and report through SARIF, a webhook or an issue. Reported attacks swapped clean templates for
    poisoned ones after upload, which is what a watch catches. Built in #49 (`holup watch`).
22. **Deep weight checks.** Opt in to reading tensor data to find NaN or infinite values, all-zero
    tensors and broken quantization scales. Catches broken quants and crude tampering. Built in #48
    (`scan --weights`, rules HU331 to HU337), local files only.
23. **Lineage report.** Walk the base-model chain from a quant back through fine-tunes to the
    original release, with licenses at each step. Built in #50 (`holup lineage`, rules HU216 to HU219).
24. **Safetensors headers.** Apply the same structural discipline to safetensors. Other scanners
    already cover safetensors, so this would widen holup more than it would add. Built in #47:
    header reads over range requests, HU021 to HU029, and the metadata and payload rules reused.
25. **Server mode.** `holup serve` exposes scanning over HTTP for registries and upload pipelines,
    packaged as a container image. Built in #46: `holup serve` and a `Dockerfile` (no image is
    published).

## Not planned

- Rendering chat templates to see what they do. holup's promise is that templates are parsed,
  never evaluated, and that stays.
- Claims about detection rates without measurements behind them.
