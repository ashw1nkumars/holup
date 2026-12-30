"""What the report formats share: which findings a file shows and in what state."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from holup.baseline import fingerprint, identity
from holup.engine import ScanResult
from holup.findings import Finding, Severity
from holup.suppress import SuppressedFinding

# Gives a file's `--fail-on` threshold (the CLI value, else the policy's), None for "none".
Threshold = Callable[[ScanResult], Severity | None]


def no_threshold(_: ScanResult) -> Severity | None:
    return None


def ordered(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: (-f.severity, f.rule_id, f.offset or 0, f.message))


@dataclass(frozen=True)
class Entry:
    finding: Finding
    state: str  # new, baselined or suppressed
    suppression: SuppressedFinding | None = None


def entries(result: ScanResult) -> list[Entry]:
    """New findings first, then baselined ones, then suppressed ones, each sorted."""
    shown = [Entry(f, "new") for f in ordered(result.findings)]
    shown += [Entry(f, "baselined") for f in ordered(result.baselined)]
    shown += [
        Entry(s.finding, "suppressed", s)
        for s in sorted(result.suppressions, key=lambda s: (s.finding.rule_id, s.finding.message))
    ]
    return shown


def fingerprints(result: ScanResult, found: list[Entry]) -> list[str]:
    """A stable id per entry: the baseline fingerprint of the file's name relative to the working
    directory, with a counter so two identical findings stay two ids."""
    name = identity(result.path, Path.cwd())
    seen: dict[str, int] = {}
    out = []
    for entry in found:
        base = fingerprint(entry.finding, name)
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return out


def fails_at(result: ScanResult, threshold: Severity | None) -> bool:
    return threshold is not None and any(f.severity >= threshold for f in result.findings)


def severity_counts(findings: list[Finding]) -> dict[Severity, int]:
    return {s: sum(1 for f in findings if f.severity == s) for s in sorted(Severity, reverse=True)}


def results_in_order(results: list[ScanResult]) -> Iterator[ScanResult]:
    yield from sorted(results, key=lambda r: r.path)
