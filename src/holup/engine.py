import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from holup.findings import Finding, Severity
from holup.fingerprints import Identity
from holup.gguf import ByteCapReached, GGUFFile, Limits, parse_bytes, parse_path, parse_source
from holup.ignore import IgnoreRules
from holup.remote import HttpSource, RemoteFile, RemoteOptions
from holup.rules import CHECKS

if TYPE_CHECKING:
    from holup.baseline import BaselineEntry
    from holup.suppress import SuppressedFinding

MAX_PER_RULE = 20


@dataclass
class ScanResult:
    path: str
    gguf: GGUFFile
    findings: list[Finding] = field(default_factory=list)
    suppressed: int = 0
    fetched: int | None = None  # bytes read over the network, for remote scans
    header_sha256: str | None = None  # bytes before the tensor data, when asked for and known
    file_sha256: str | None = None  # SHA-256 of the whole file, when it was hashed or published
    identities: list[Identity] = field(default_factory=list)  # chat templates vs the database
    suppressions: "list[SuppressedFinding]" = field(default_factory=list)  # hidden by [[suppress]]
    baseline_applied: bool = False
    baselined: list[Finding] = field(default_factory=list)  # known findings; `findings` is new
    fixed: "list[BaselineEntry]" = field(default_factory=list)  # in the baseline, gone now

    @property
    def worst(self) -> Severity | None:
        return max((f.severity for f in self.findings), default=None)


def _cap_per_rule(findings: list[Finding]) -> list[Finding]:
    """Keep the first findings of each rule so one hostile table cannot flood the report."""
    seen: Counter[str] = Counter()
    kept: list[Finding] = []
    first: dict[str, Finding] = {}
    for finding in findings:
        seen[finding.rule_id] += 1
        first.setdefault(finding.rule_id, finding)
        if seen[finding.rule_id] <= MAX_PER_RULE:
            kept.append(finding)
    for rule_id, total in seen.items():
        if total > MAX_PER_RULE:
            base = first[rule_id]
            msg = f"{total - MAX_PER_RULE} more findings of this rule were not listed"
            kept.append(Finding(rule_id, base.severity, base.category, msg))
    return kept


def analyze(gguf: GGUFFile) -> list[Finding]:
    findings = [f for check in CHECKS for f in check(gguf)]
    return _cap_per_rule(findings)


def scan_bytes(data: bytes, name: str = "<memory>", limits: Limits | None = None) -> ScanResult:
    gguf = parse_bytes(data, limits, name)
    return ScanResult(name, gguf, analyze(gguf))


def _header_end(gguf: GGUFFile) -> int | None:
    """Where the tensor data starts, if the header was read in full and fits in the file."""
    end = gguf.data_start
    return end if gguf.complete and end is not None and 0 < end <= gguf.size else None


def _file_header_digest(path: str | Path, end: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        left = end
        while left and (chunk := handle.read(min(left, 1 << 20))):
            digest.update(chunk)
            left -= len(chunk)
    return digest.hexdigest() if not left else ""


def scan_path(
    path: str | Path,
    limits: Limits | None = None,
    ignore: IgnoreRules | None = None,
    header_hash: bool = False,
) -> ScanResult:
    """Scan one file. Raises OSError if it cannot be read.

    With `header_hash`, also hash the bytes from the start of the file to the tensor data.
    """
    gguf = parse_path(path, limits)
    findings = analyze(gguf)
    header = None
    end = _header_end(gguf) if header_hash else None
    if end is not None:
        header = _file_header_digest(path, end) or None
    if ignore is None:
        return ScanResult(str(path), gguf, findings, header_sha256=header)
    kept = [f for f in findings if not ignore.suppresses(f, path)]
    return ScanResult(str(path), gguf, kept, len(findings) - len(kept), header_sha256=header)


def scan_remote(
    file: RemoteFile,
    options: RemoteOptions,
    limits: Limits | None = None,
    ignore: IgnoreRules | None = None,
    header_hash: bool = False,
) -> ScanResult:
    """Scan a file over HTTP without downloading it. Raises OSError (RemoteError) on failure."""
    header = None
    with HttpSource(file.url, options) as source:
        gguf = parse_source(source, limits, file.display)
        findings = analyze(gguf)
        end = _header_end(gguf) if header_hash else None
        if end is not None:
            try:
                header = hashlib.sha256(source.read(0, end)[:end]).hexdigest()
            except ByteCapReached:
                header = None
        fetched = source.fetched
    suppressed = 0
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, file.display)]
        suppressed, findings = len(findings) - len(kept), kept
    return ScanResult(file.display, gguf, findings, suppressed, fetched, header)
