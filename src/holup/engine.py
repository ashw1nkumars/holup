import hashlib
import mmap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from holup.findings import Finding, Severity
from holup.fingerprints import Identity
from holup.gguf import (
    BufferSource,
    ByteCapReached,
    GGUFFile,
    Limits,
)
from holup.ignore import IgnoreRules
from holup.payload import BufferRanges
from holup.remote import HttpSource, RemoteFile, RemoteOptions
from holup.rules import checks_for
from holup.rules.payload import PayloadResult, inspect_payload
from holup.safetensors import parse_any_source

if TYPE_CHECKING:
    from holup.baseline import BaselineEntry
    from holup.cardcheck import CardCheck
    from holup.lineage import Lineage
    from holup.suppress import SuppressedFinding

MAX_PER_RULE = 20
UNCLAIMED_RULES = frozenset({"HU016", "HU028", "HU029"})


@dataclass
class ScanResult:
    path: str
    gguf: GGUFFile
    findings: list[Finding] = field(default_factory=list)
    suppressed: int = 0
    fetched: int | None = None  # bytes read over the network, for remote scans
    tail_fetched: int | None = None  # of `fetched`, the bytes read to inspect unclaimed regions
    header_sha256: str | None = None  # bytes before the tensor data, when asked for and known
    file_sha256: str | None = None  # SHA-256 of the whole file, when it was hashed or published
    identities: list[Identity] = field(default_factory=list)  # chat templates vs the database
    card_check: "CardCheck | None" = None  # license and base model vs the model cards
    lineage: "Lineage | None" = None  # the base-model chain, from the model cards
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


def merge_payload(findings: list[Finding], payload: PayloadResult) -> list[Finding]:
    """Add the payload findings, dropping the findings they explain: HU016 for a region they
    identify, HU202 and HU203 for a metadata value they identify."""
    kept = [
        f
        for f in findings
        if not (f.rule_id in UNCLAIMED_RULES and f.offset in payload.replaced_offsets)
        and not (f.rule_id in ("HU202", "HU203") and f.location in payload.covered)
    ]
    return kept + payload.findings


def analyze(gguf: GGUFFile, payload: PayloadResult | None = None) -> list[Finding]:
    findings = [f for check in checks_for(gguf) for f in check(gguf)]
    if payload is not None:
        findings = merge_payload(findings, payload)
    return _cap_per_rule(findings)


def scan_bytes(data: bytes, name: str = "<memory>", limits: Limits | None = None) -> ScanResult:
    gguf = parse_any_source(BufferSource(data), limits, name)
    payload = inspect_payload(gguf, BufferSource(data), BufferRanges(data))
    return ScanResult(name, gguf, analyze(gguf, payload))


def parse_and_inspect(
    path: str | Path, limits: Limits | None = None
) -> tuple[GGUFFile, PayloadResult | None]:
    """Memory-map a file, parse it and run the payload rules while the map is open."""
    with open(path, "rb") as handle:
        if handle.seek(0, 2) == 0:
            return parse_any_source(BufferSource(b""), limits, str(path)), None
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            gguf = parse_any_source(BufferSource(mapped), limits, str(path))
            return gguf, inspect_payload(gguf, BufferSource(mapped), BufferRanges(mapped))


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
    gguf, payload = parse_and_inspect(path, limits)
    findings = analyze(gguf, payload)
    header = None
    end = _header_end(gguf) if header_hash else None
    if end is not None:
        header = _file_header_digest(path, end) or None
    if ignore is None:
        return ScanResult(Path(path).as_posix(), gguf, findings, header_sha256=header)
    kept = [f for f in findings if not ignore.suppresses(f, path)]
    return ScanResult(
        Path(path).as_posix(), gguf, kept, len(findings) - len(kept), header_sha256=header
    )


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
        gguf = parse_any_source(source, limits, file.display)
        payload = inspect_payload(gguf, source, source, options.max_tail_bytes)
        findings = analyze(gguf, payload)
        end = _header_end(gguf) if header_hash else None
        if end is not None:
            try:
                header = hashlib.sha256(source.read(0, end)[:end]).hexdigest()
            except ByteCapReached:
                header = None
        fetched = source.fetched
        tail_fetched = source.extra_fetched
    suppressed = 0
    if ignore is not None:
        kept = [f for f in findings if not ignore.suppresses(f, file.display)]
        suppressed, findings = len(findings) - len(kept), kept
    return ScanResult(file.display, gguf, findings, suppressed, fetched, tail_fetched, header)
