from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from holup.findings import Finding, Severity
from holup.gguf import GGUFFile, Limits, parse_bytes, parse_path, parse_source
from holup.ignore import IgnoreRules
from holup.remote import HttpSource, RemoteFile, RemoteOptions
from holup.rules import CHECKS

MAX_PER_RULE = 20


@dataclass
class ScanResult:
    path: str
    gguf: GGUFFile
    findings: list[Finding] = field(default_factory=list)
    suppressed: int = 0
    fetched: int | None = None  # bytes read over the network, for remote scans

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


def scan_path(
    path: str | Path, limits: Limits | None = None, ignore: IgnoreRules | None = None
) -> ScanResult:
    """Scan one file. Raises OSError if it cannot be read."""
    gguf = parse_path(path, limits)
    findings = analyze(gguf)
    if ignore is None:
        return ScanResult(str(path), gguf, findings)
    kept = [f for f in findings if not ignore.suppresses(f, path)]
    return ScanResult(str(path), gguf, kept, len(findings) - len(kept))


def scan_remote(
    file: RemoteFile,
    options: RemoteOptions,
    limits: Limits | None = None,
    ignore: IgnoreRules | None = None,
) -> ScanResult:
    """Scan a file over HTTP without downloading it. Raises OSError (RemoteError) on failure."""
    with HttpSource(file.url, options) as source:
        gguf = parse_source(source, limits, file.display)
        findings = analyze(gguf)
        fetched = source.fetched
    suppressed = 0
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, file.display)]
        suppressed, findings = len(findings) - len(kept), kept
    return ScanResult(file.display, gguf, findings, suppressed, fetched)
