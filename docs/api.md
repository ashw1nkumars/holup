# Python API

`holup` can be called from Python, so a loader or a registry checks a model at the moment it
matters. The surface is small and stable, typed (the wheel ships `py.typed`), and has no
dependency beyond `jinja2`. `import holup` is cheap: the scanner is imported on first use, and
the HTTP stack only when a remote target is scanned.

```python
import holup

report = holup.check("models/")  # scan, never raises for a bad model
if not report.ok:
    print(report.to_text())

holup.require_clean("model.gguf")  # raises holup.UnsafeModelError instead
```

## `holup.check(*targets, ...) -> Report`

Targets are anything `holup scan` takes: files, directories, `https://` URLs, `hf://ORG/REPO`
targets (header bytes only, nothing is downloaded) and store targets such as `ollama://llama3.2`.
It uses the same pipeline as the command line, so the policy, the ignore file and the severity
thresholds behave the same. Nothing is printed.

| Argument | Meaning |
| --- | --- |
| `policy` | `None` (default) finds `holup.toml` or `[tool.holup]` in the working directory like the CLI. `False` uses none. A path loads that file. A parsed `holup.Policy` (from `holup.load_policy(path)`) is used as given. |
| `fail_on` | A severity (`"info"` to `"critical"`) or `"none"`. Wins over the policy's `fail-on`. Default: the policy's, else `"medium"`. |
| `online` | Compare chat templates with the upstream model's, as `scan --online` does. Needs network. |
| `upstream` | `"hf://ORG/REPO[@REV]"`, to compare against that repository instead. |
| `fingerprints` | Compare chat templates with the official ones in the offline database (default `True`), as `scan` does unless `--no-fingerprints`. |
| `known_bad`, `hash_files` | A known-bad list (a path, or a `holup.knownbad.KnownBad`) and, as `--hash-files`, whether to hash local files in full for its whole-file entries. A bad list raises `ValueError`. |
| `weights`, `weights_sample` | Also read the tensor data of local files, as `scan --weights` and `--weights-sample PERCENT` do (rules `HU331` to `HU337`). `weights_sample` is a percentage from 1 to 100 and implies `weights`; anything else raises `ValueError`. Remote targets are not read. |
| `lora`, `mmproj` | Adapter and projector files to pair with the one base model given as the target, as `--lora` and `--mmproj` on `scan`. Their findings include the pair checks `HU321` to `HU325`. More than one target together with these raises `ValueError`. |
| `ignore_file` | Path (or parsed rules). Default: `.holupignore` if present. |
| `baseline` | Path to a file from `holup baseline create` (or a `holup.Baseline` from `holup.load_baseline(path)`). Baselined findings leave `findings`, only new ones can fail the report. A bad file raises `holup.BaselineError`. |
| `by_magic`, `verify_blobs` | As the CLI flags of the same names. |
| `max_remote_bytes`, `timeout`, `max_tail_bytes` | Limits for remote targets. `max_tail_bytes` caps the bytes fetched per file to inspect what no tensor claims (default 2 MiB, 0 turns it off). |
| `max_string_bytes`, `max_array_length`, `max_array_depth` | Reader limits. |

It raises `ValueError` for options it cannot use (no targets, an unknown severity, a policy that
fails validation, which is `holup.PolicyError`) and `OSError` for an ignore file it cannot read.
A target that cannot be read or fetched is not an exception: it is an entry in `Report.errors`
and makes `Report.ok` false, because a check that did not run is not a pass. `FileResult.suppressions` lists the findings hidden by `[[suppress]]` entries in the policy file, each a `SuppressedFinding(finding, reason, owner, expires)`.

## `Report`

| Member | Meaning |
| --- | --- |
| `ok` | No finding at or above the effective threshold, and no errors. |
| `findings` | Every finding, as `ReportFinding(file, rule_id, severity, category, message, location, offset)`. `severity` is a `holup.Severity` (ordered, with `.label`). |
| `files` | One `FileResult(path, findings, suppressed, baselined, suppressions, fixed, size, error, failed)` per scanned target, plus one with `error` set for each target that could not be scanned. |
| `baselined`, `fixed` | With a baseline: how many findings it absorbed, and the baseline entries (`BaselineEntry`) whose findings are gone from the files scanned. |
| `blocked` | The files that have a finding at or above their threshold. |
| `worst` | The highest severity among the findings, or `None`. |
| `errors` | A message per target that could not be scanned. |
| `to_text()`, `to_json()`, `to_sarif()` | The documents `holup scan` writes, byte for byte. |
| `to_dict()` | The JSON document, parsed. |

## `holup.require_clean(*targets, **options) -> Report`

The same arguments as `check`. Returns the report when it is `ok`, otherwise raises
`holup.UnsafeModelError`. The exception message names the files and rules, and `exc.report` is
the full `Report`.

## Examples

Refuse to load an unsafe model with llama-cpp-python (holup does not depend on it; this is your
code):

```python
import holup
from llama_cpp import Llama


def load(model_path: str, **kwargs) -> Llama:
    holup.require_clean(model_path)
    return Llama(model_path=model_path, **kwargs)


try:
    llm = load("models/Qwen3.5-9B-Q6_K.gguf", n_ctx=4096)
except holup.UnsafeModelError as exc:
    for finding in exc.report.findings:
        print(finding.rule_id, finding.severity.label, finding.message)
    raise
```

Scan the file the user is about to load, which is not necessarily the one they scanned earlier:
the check reads the file at the moment you call it.

A registry upload hook that rejects a file and records why:

```python
from pathlib import Path

import holup


def on_upload(path: Path, policy_file: Path) -> dict[str, object]:
    report = holup.check(path, policy=policy_file, fail_on="medium")
    if not report.ok:
        return {"accepted": False, "reasons": report.errors or report.to_dict()["files"]}
    return {"accepted": True, "sarif": report.to_sarif()}
```

CI, or a service that wants the findings as data:

```python
report = holup.check("hf://ORG/REPO/model-Q4_K_M.gguf", online=True)
for file in report.files:
    print(file.path, file.error or [f.rule_id for f in file.findings])
```

## What a clean report means

holup reads headers: structure, metadata, the chat template, the tokenizer. It reads no tensor
data and runs nothing. A clean report says the file raised no findings, not that the weights are
safe, and a remote scan does not pin the bytes you download later. See [What it does not do](limitations.md).
