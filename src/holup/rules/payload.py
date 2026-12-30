"""Rules about content hidden where no loader reads it: after the tensors, between them, or in
long binary metadata values. They need the bytes themselves, so they are not part of CHECKS;
`inspect_payload` runs them for a file in hand or one read over HTTP ranges."""

from dataclasses import dataclass, field

from holup.findings import Finding, Rule, Severity
from holup.gguf import ArrayValue, ByteSource, GGUFFile, MetaEntry
from holup.payload import (
    ARCHIVE,
    EXECUTABLE,
    PICKLE,
    SCRIPT,
    Hit,
    RangeReader,
    Region,
    RegionReport,
    analyze_sample,
    identify,
    is_unexplained_blob,
    sample_all,
    sample_budget,
    unclaimed_regions,
)
from holup.rules.metadata import BIG_STRING_EXEMPT
from holup.rules.template import TEMPLATE_KEY
from holup.textutil import printable

CAT = "payload"
MAX_REGIONS = 64
MAX_REMOTE_REGIONS = 8
MIN_REMOTE_READ = 4096
META_MIN_BYTES = 64
META_MAX_BYTES = 1 << 20


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


EXECUTABLE_FOUND = _r(
    "HU701",
    "Executable code hidden in the file",
    Severity.CRITICAL,
    "A Windows, Linux, macOS or Java executable sits in bytes no tensor claims (after the last "
    "tensor, between tensors, or before the first one) or inside a metadata value, and its header "
    "checks out: a PE file has a valid PE header, an ELF file a coherent ELF header. A runtime "
    "never reads those bytes, so their only purpose is to be extracted and run by something else, "
    "for example by a command in a chat template or a setup script. Files over 2 GB are skipped "
    "by some hosting scanners. The finding replaces HU016 for the region and, for a metadata "
    "value, HU202 and HU203.",
)
ARCHIVE_FOUND = _r(
    "HU702",
    "Archive or compressed stream hidden in the file",
    Severity.HIGH,
    "A ZIP, JAR, tar, 7-Zip, RAR, gzip, zlib, bzip2 or xz stream sits in bytes no tensor claims "
    "or in a metadata value, and its header is valid. Archives carry other files, including "
    "executables, and hide their content from scanners that look at raw bytes. Use `holup carve` "
    "to write the region out as an inert file. The finding replaces HU016 for the region and, for "
    "a metadata value, HU202 and HU203.",
)
SCRIPT_FOUND = _r(
    "HU703",
    "Script hidden in the file",
    Severity.HIGH,
    "A shell, Python, PowerShell or other script sits in bytes no tensor claims or in a metadata "
    "value. It starts with a shebang line or holds several download-and-run idioms (curl piped to "
    "a shell, encoded PowerShell, os.system, base64 decoding). Nothing loads a script from a "
    "model file, so it is there to be run by hand or by an agent. In metadata, three or more "
    "idioms are needed, because documentation quotes install commands. Chat templates have "
    "their own rules (HU101 to HU112). The finding replaces HU016 for the region and, for a "
    "metadata value, HU202 and HU203.",
)
PICKLE_FOUND = _r(
    "HU704",
    "Python pickle hidden in the file",
    Severity.HIGH,
    "A Python pickle stream sits in bytes no tensor claims or in a metadata value. GGUF loaders "
    "never unpickle anything, but pickle is the classic container for code that runs when it is "
    "loaded, and a script that extracts the bytes and calls pickle.load would run it. The "
    "severity is raised to critical when the stream imports os, subprocess, builtins or similar "
    "modules. The finding replaces HU016 for the region and, for a metadata value, HU202 and "
    "HU203.",
)
HIGH_ENTROPY_BLOB = _r(
    "HU705",
    "Large high-entropy region that no tensor claims",
    Severity.MEDIUM,
    "At least 4 KiB of bytes after, between or before the tensors look random (entropy of 7.5 "
    "bits per byte or more) and match no known format. Encrypted or compressed payloads look like "
    "this, and so does stripped debug data nobody should ship. It replaces HU016 for the region, "
    "which only says the bytes belong to no tensor. HU016 still reports unclaimed regions that "
    "are small, low in entropy or all zeros.",
)
NOT_INSPECTED = _r(
    "HU706",
    "Unclaimed bytes were not inspected",
    Severity.INFO,
    "Bytes that no tensor claims exist, but this scan did not read them: the remote tail check "
    "is off (--max-tail-bytes 0), its byte budget ran out, the server ignores range requests, or "
    "a read failed. The file is not cleared of hidden payloads. Scan a local copy, or raise "
    "--max-tail-bytes.",
)

RULES = (
    EXECUTABLE_FOUND,
    ARCHIVE_FOUND,
    SCRIPT_FOUND,
    PICKLE_FOUND,
    HIGH_ENTROPY_BLOB,
    NOT_INSPECTED,
)
_FAMILY_RULE = {EXECUTABLE: EXECUTABLE_FOUND, ARCHIVE: ARCHIVE_FOUND, SCRIPT: SCRIPT_FOUND}
_FAMILY_RULE[PICKLE] = PICKLE_FOUND


@dataclass
class PayloadResult:
    findings: list[Finding] = field(default_factory=list)
    replaced_offsets: set[int] = field(default_factory=set)  # HU016 findings to drop
    covered: set[str] = field(default_factory=set)  # locations whose HU202/HU203 to drop
    reports: list[RegionReport] = field(default_factory=list)
    metadata_hits: list[tuple[MetaEntry, list[Hit]]] = field(default_factory=list)
    skipped: list[tuple[Region, str]] = field(default_factory=list)


def _hit_finding(hit: Hit, where: str, extra: str, offset: int | None) -> Finding:
    rule = _FAMILY_RULE[hit.family]
    severity = Severity.CRITICAL if hit.dangerous else None
    detail = f" ({hit.detail})" if hit.detail else ""
    via = " encoded as base64" if hit.base64 else ""
    message = f"{hit.name}{via}{detail}{extra}"
    return rule.finding(message, where, offset, severity)


def _region_findings(report: RegionReport) -> list[Finding]:
    region = report.region
    where = f"bytes {region.start}..{region.end} ({region.describe})"
    digest = f"sha256 {report.sha256}" if report.sha256 else "partly read, no sha256"
    entropy = f"entropy {report.entropy:.2f}" if report.entropy is not None else "entropy n/a"
    extra = f"; region of {region.length} bytes, {entropy}, {digest}"
    findings = [_hit_finding(h, where, extra, h.offset) for h in report.hits]
    if findings:
        return findings
    if is_unexplained_blob(report):
        message = f"{region.length} bytes of random-looking data{extra[1:]}"
        return [HIGH_ENTROPY_BLOB.finding(message, where, region.start)]
    return []


def _meta_where(entry: MetaEntry) -> str:
    return f"metadata {entry.key!r}"


def _metadata_hits(gguf: GGUFFile, source: ByteSource) -> list[tuple[MetaEntry, list[Hit]]]:
    found: list[tuple[MetaEntry, list[Hit]]] = []
    for entry in gguf.metadata:
        value = entry.value
        data: bytes | None = None
        if isinstance(value, ArrayValue) and value.data_offset is not None:
            if value.length >= META_MIN_BYTES:
                n = min(value.length, META_MAX_BYTES)
                data = bytes(memoryview(source.read(value.data_offset, n))[:n])
        elif isinstance(value, str) and len(value) >= META_MIN_BYTES:
            is_template = entry.key == TEMPLATE_KEY or entry.key.startswith(TEMPLATE_KEY + ".")
            if not is_template and entry.key not in BIG_STRING_EXEMPT:
                data = value.encode("utf-8")[:META_MAX_BYTES]
        if data is None:
            continue
        hits = identify(data, 0, embedded=isinstance(value, ArrayValue), markers_needed=3)
        if hits:
            found.append((entry, hits))
    return found


def _metadata_findings(found: list[tuple[MetaEntry, list[Hit]]]) -> list[Finding]:
    findings = []
    for entry, hits in found:
        where = _meta_where(entry)
        for hit in hits:
            extra = f"; at byte {hit.offset} of the value"
            findings.append(_hit_finding(hit, where, extra, entry.offset))
    return findings


@dataclass(frozen=True)
class Planned:
    region: Region
    allot: int | None  # bytes to read, or None when the region is skipped
    why: str = ""


def plan_regions(regions: list[Region], budget: int | None) -> list[Planned]:
    """Decide which unclaimed regions to read and how much of each.

    `budget` is None for a local file (every region in full) or the most bytes to read in all.
    The tail comes first, because that is where a payload is appended.
    """
    remote = budget is not None
    ordered = sorted(regions, key=lambda r: (r.kind != "tail", r.start))
    limit = MAX_REMOTE_REGIONS if remote else MAX_REGIONS
    remaining = budget or 0
    plan: list[Planned] = []
    for index, region in enumerate(ordered):
        if index >= limit:
            plan.append(Planned(region, None, "too many unclaimed regions to read"))
        elif not remote:
            plan.append(Planned(region, region.length))
        elif remaining < min(MIN_REMOTE_READ, region.length):
            plan.append(
                Planned(
                    region, None, "the byte budget ran out" if budget else "the tail check is off"
                )
            )
        else:
            allot = min(remaining, region.length)
            remaining -= allot
            plan.append(Planned(region, allot))
    return plan


def planned_ranges(plan: list[Planned]) -> list[tuple[int, int]]:
    """The exact byte ranges a remote read of this plan asks for (all of a region, or both ends)."""
    out: list[tuple[int, int]] = []
    for item in plan:
        if item.allot is None:
            continue
        region = item.region
        if item.allot >= region.length:
            out.append((region.start, region.end))
        else:
            head = item.allot // 2
            out += [
                (region.start, region.start + head),
                (region.end - (item.allot - head), region.end),
            ]
    return out


def inspect_payload(
    gguf: GGUFFile,
    source: ByteSource | None,
    ranges: RangeReader | None,
    budget: int | None = None,
) -> PayloadResult:
    """Run the payload rules.

    `source` serves the metadata values (they lie inside the header, so no fetching), `ranges`
    serves the unclaimed regions. `budget` is None for a local file, where every region is read in
    full, or the most bytes to read for a remote one.
    """
    result = PayloadResult()
    if source is not None:
        result.metadata_hits = _metadata_hits(gguf, source)
        result.findings += _metadata_findings(result.metadata_hits)
        result.covered = {_meta_where(entry) for entry, _ in result.metadata_hits}
    for item in plan_regions(unclaimed_regions(gguf), budget):
        region = item.region
        if item.allot is None or ranges is None:
            result.skipped.append((region, item.why or "no way to read them"))
            continue
        try:
            if budget is None:
                sample = sample_all(ranges, region)
            else:
                sample = sample_budget(ranges, region, item.allot)
        except OSError as exc:
            result.skipped.append((region, f"a read failed: {exc}"))
            continue
        report = analyze_sample(sample)
        result.reports.append(report)
        found = _region_findings(report)
        if found:
            result.findings += found
            result.replaced_offsets.add(region.start)
    for region, why in result.skipped:
        where = f"bytes {region.start}..{region.end} ({region.describe})"
        message = f"{region.length} unclaimed bytes were not read: {printable(why, 80)}"
        result.findings.append(NOT_INSPECTED.finding(message, where, region.start))
    return result


def rule_id_for(hit: Hit) -> str:
    return _FAMILY_RULE[hit.family].id
