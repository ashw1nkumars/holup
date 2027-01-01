# Configuration

A policy file, baselines, suppressions and the ignore file.

## Policy as code

A policy file says once which models a team accepts, and every `holup scan` (CI, pre-commit,
a laptop) enforces it. It is read from `holup.toml` in the working directory, else from a
`[tool.holup]` table in `pyproject.toml`; `--policy FILE` names one and `--no-policy` skips it.
Violations are ordinary findings, so `.holupignore`, `--fail-on`, exit codes, JSON and SARIF all
apply. A realistic file is in [examples/holup.toml](../examples/holup.toml).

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

```bash
holup policy check [--policy FILE] [--format json]   # validate, print the effective policy
holup policy init [--output holup.toml]              # a commented starter; never overwrites
```

The GitHub Action takes the file as `policy:` (see [GitHub Actions](integrations.md#github-actions)), and the pre-commit hook finds
`holup.toml` by itself because hooks run from the repository root.

## Baselines and suppressions

To adopt holup in CI without fixing every existing finding first, record what is there now and
fail only on what is new.

```bash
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

## Ignore file

`.holupignore` in the working directory is read automatically, or pass `--ignore-file`.

```text
# ignore a rule everywhere
HU205
# ignore a rule for matching files (no slash: file name; otherwise path relative to this file)
HU111 models/experimental/*.gguf
# ignore every rule for a file
* vendor/known-odd.gguf
```

Unknown rule ids are an error, so a typo cannot quietly turn a check off.
