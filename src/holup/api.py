"""The Python API: scan targets with the same pipeline as `holup scan` and get a Report.

import holup

holup.require_clean("model.gguf")   # raises holup.UnsafeModelError when it is not
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from holup.baseline import Baseline, BaselineEntry, resolve_baseline
from holup.engine import ScanResult
from holup.findings import Severity
from holup.gguf import Limits
from holup.ignore import IgnoreRules
from holup.knownbad import KnownBad
from holup.pairing import plan
from holup.pipeline import (
    Outcome,
    ScanSettings,
    check_signing_ready,
    fails,
    parse_upstream,
    resolve_ignore,
    resolve_known_bad,
    resolve_policy,
    run_scan,
)
from holup.policy import Policy
from holup.remote import RemoteOptions
from holup.report import render_json, render_sarif, render_text
from holup.suppress import SuppressedFinding
from holup.textutil import printable


@dataclass(frozen=True)
class ReportFinding:
    """One finding, with the file it belongs to."""

    file: str
    rule_id: str
    severity: Severity
    category: str
    message: str
    location: str | None = None
    offset: int | None = None


@dataclass(frozen=True)
class FileResult:
    """One scanned target. `error` is set, with no findings, when it could not be scanned."""

    path: str
    findings: tuple[ReportFinding, ...] = ()
    suppressed: int = 0  # findings dropped by the ignore file
    baselined: int = 0  # findings already in the baseline (`findings` holds the new ones)
    suppressions: tuple[SuppressedFinding, ...] = ()  # hidden by [[suppress]], with reasons
    fixed: tuple[BaselineEntry, ...] = ()  # in the baseline but gone from the file
    size: int | None = None
    error: str | None = None
    failed: bool = False  # a finding at or above this file's threshold

    @property
    def worst(self) -> Severity | None:
        return max((f.severity for f in self.findings), default=None)


class Report:
    """The result of `check`. `.ok` is the verdict; the rest is the evidence."""

    def __init__(self, outcome: Outcome, fail_on: str | None, policy: Policy | None) -> None:
        self._results: list[ScanResult] = list(outcome.results)
        files = [
            FileResult(
                r.path,
                tuple(
                    ReportFinding(
                        r.path, f.rule_id, f.severity, f.category, f.message, f.location, f.offset
                    )
                    for f in r.findings
                ),
                r.suppressed,
                len(r.baselined),
                tuple(r.suppressions),
                tuple(r.fixed),
                r.gguf.size,
                None,
                fails(r, fail_on, policy),
            )
            for r in outcome.results
        ]
        files += [FileResult(e.target, error=e.message) for e in outcome.errors]
        self.files: list[FileResult] = files
        self.errors: list[str] = [e.message for e in outcome.errors]

    @property
    def findings(self) -> list[ReportFinding]:
        return [f for file in self.files for f in file.findings]

    @property
    def fixed(self) -> list[BaselineEntry]:
        """Baseline entries whose findings are gone from the files scanned."""
        return [e for file in self.files for e in file.fixed]

    @property
    def baselined(self) -> int:
        """How many findings the baseline absorbed."""
        return sum(file.baselined for file in self.files)

    @property
    def worst(self) -> Severity | None:
        """The highest severity among the findings, or None when there are none."""
        return max((f.severity for f in self.findings), default=None)

    @property
    def blocked(self) -> list[FileResult]:
        """The files with a finding at or above their threshold."""
        return [f for f in self.files if f.failed]

    @property
    def ok(self) -> bool:
        """No finding at or above the effective threshold, and every target was scanned."""
        return not self.errors and not self.blocked

    def to_text(self) -> str:
        return render_text(self._results)

    def to_json(self) -> str:
        """The document `holup scan --format json` writes."""
        return render_json(self._results)

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = json.loads(self.to_json())
        return document

    def to_sarif(self) -> str:
        """The document `holup scan --format sarif` writes."""
        return render_sarif(self._results)

    def __iter__(self) -> Iterator[FileResult]:
        return iter(self.files)

    def __repr__(self) -> str:
        return (
            f"Report(ok={self.ok}, files={len(self.files)}, findings={len(self.findings)}, "
            f"errors={len(self.errors)})"
        )


class UnsafeModelError(Exception):
    """Raised by `require_clean`. The report that failed is `.report`."""

    def __init__(self, report: Report) -> None:
        self.report = report
        super().__init__(_summary(report))


def _summary(report: Report) -> str:
    parts: list[str] = []
    for file in report.blocked:
        hits = sorted({f"{f.rule_id} ({f.severity.label})" for f in file.findings}, reverse=True)
        parts.append(f"{printable(file.path, 200)}: {', '.join(hits[:5])}")
    parts += [f"not scanned: {printable(e, 200)}" for e in report.errors]
    return "holup refused the model: " + "; ".join(parts)


def check(
    *targets: str | Path,
    lora: Sequence[str | Path] = (),
    mmproj: Sequence[str | Path] = (),
    policy: Policy | str | Path | bool | None = None,
    fail_on: str | None = None,
    online: bool = False,
    ignore_file: str | Path | IgnoreRules | None = None,
    baseline: Baseline | str | Path | None = None,
    upstream: str | None = None,
    fingerprints: bool = True,
    known_bad: KnownBad | str | Path | None = None,
    hash_files: bool = False,
    by_magic: bool = False,
    verify_blobs: bool = False,
    weights: bool = False,
    weights_sample: int | None = None,
    max_remote_bytes: int | None = None,
    timeout: float | None = None,
    max_tail_bytes: int | None = None,
    max_string_bytes: int | None = None,
    max_array_length: int | None = None,
    max_array_depth: int | None = None,
) -> Report:
    """Scan targets and return a Report. Nothing is printed and nothing is executed.

    Targets are what `holup scan` takes: files, directories, `https://` URLs, `hf://` targets
    and store targets such as `ollama://llama3.2`. A target that cannot be read is an entry in
    `Report.errors`, never an exception, and makes `Report.ok` false.

    `policy`: None finds `holup.toml` (or `[tool.holup]`) in the working directory, False uses
    none, a path loads that file, a parsed `Policy` is used as given. `fail_on` is a severity or
    "none" and wins over the policy's. `ignore_file` defaults to `.holupignore` if present.
    `baseline` is a file from `holup baseline create`: its findings move out of `findings` (see
    `FileResult.baselined` and `.fixed`) and only new findings can fail the report.
    `online` compares chat templates with the upstream model's (needs network). Without it,
    templates are still compared with the official ones in the offline fingerprint database
    unless `fingerprints` is False. `known_bad` is a list (a path or a loaded `KnownBad`) of
    SHA-256 values to flag, see `holup.knownbad`; `hash_files` also hashes local files in full
    to check its whole-file entries. A bad list raises ValueError.

    `weights` also reads the tensor data of local files and checks it (rules HU331 to HU337: NaN
    or infinite values and quantization scales, zeroed tensors). It is slow on large models;
    `weights_sample` (1 to 100) reads only that percentage of each large tensor and implies
    `weights`. Remote targets are not read.

    `lora` and `mmproj` pair adapters and projectors with the one base model named as the target
    (see `holup scan BASE --lora A --mmproj P`): their findings include the pair checks.

    Raises ValueError for unusable options (no targets, an unknown severity, a bad policy or
    ignore file or baseline, a bad `HF_ENDPOINT`) and OSError for an ignore file that cannot be
    read.
    """
    if not targets:
        raise ValueError("give at least one target")
    policy = resolve_policy(policy)
    check_signing_ready(policy)
    settings = ScanSettings(
        options=RemoteOptions.from_env(max_remote_bytes, timeout, max_tail_bytes=max_tail_bytes),
        limits=Limits(
            **{
                k: v
                for k, v in {
                    "max_string_bytes": max_string_bytes,
                    "max_array_length": max_array_length,
                    "max_array_depth": max_array_depth,
                }.items()
                if v is not None
            }
        ),
        ignore=resolve_ignore(ignore_file),
        policy=policy,
        baseline=resolve_baseline(baseline),
        fail_on=fail_on,
        online=online,
        upstream=parse_upstream(upstream) if upstream else None,
        fingerprints=fingerprints,
        known_bad=resolve_known_bad(known_bad, policy),
        hash_files=hash_files,
        by_magic=by_magic,
        verify_blobs=verify_blobs,
        weights=weights,
        weights_sample=weights_sample,
    )
    names, roles = plan([str(t) for t in targets], [str(x) for x in lora], [str(x) for x in mmproj])
    outcome = run_scan(names, settings, roles=roles)
    return Report(outcome, fail_on, settings.policy)


def require_clean(
    *targets: str | Path,
    lora: Sequence[str | Path] = (),
    mmproj: Sequence[str | Path] = (),
    policy: Policy | str | Path | bool | None = None,
    fail_on: str | None = None,
    online: bool = False,
    ignore_file: str | Path | IgnoreRules | None = None,
    baseline: Baseline | str | Path | None = None,
    upstream: str | None = None,
    fingerprints: bool = True,
    known_bad: KnownBad | str | Path | None = None,
    hash_files: bool = False,
    by_magic: bool = False,
    verify_blobs: bool = False,
    weights: bool = False,
    weights_sample: int | None = None,
    max_remote_bytes: int | None = None,
    timeout: float | None = None,
    max_tail_bytes: int | None = None,
    max_string_bytes: int | None = None,
    max_array_length: int | None = None,
    max_array_depth: int | None = None,
) -> Report:
    """`check`, then raise UnsafeModelError (carrying the report) unless the report is ok."""
    report = check(
        *targets,
        lora=lora,
        mmproj=mmproj,
        policy=policy,
        fail_on=fail_on,
        online=online,
        ignore_file=ignore_file,
        baseline=baseline,
        upstream=upstream,
        fingerprints=fingerprints,
        known_bad=resolve_known_bad(known_bad, policy),
        hash_files=hash_files,
        by_magic=by_magic,
        verify_blobs=verify_blobs,
        weights=weights,
        weights_sample=weights_sample,
        max_remote_bytes=max_remote_bytes,
        timeout=timeout,
        max_tail_bytes=max_tail_bytes,
        max_string_bytes=max_string_bytes,
        max_array_length=max_array_length,
        max_array_depth=max_array_depth,
    )
    if not report.ok:
        raise UnsafeModelError(report)
    return report
