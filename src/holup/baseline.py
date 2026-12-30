"""Baselines: adopt holup in CI without fixing every existing finding first.

`holup baseline create` records the findings a scan reports now. `holup scan --baseline FILE`
then reports only findings that are not in the file, and `--fail-on` applies to those alone.

The file is JSON, written sorted with one finding per line so a diff shows what changed:

    {
      "tool": "holup",
      "format": "holup-baseline",
      "version": 1,
      "findings": [
        {"fingerprint": "...", "file": "m/a.gguf", "rule_id": "HU101", "severity": "high", ...},
        ...
      ]
    }

A fingerprint is the SHA-256 of the rule id, the file identity and the evidence. The identity is
the path relative to the baseline file's directory (absolute outside it), or the store or URL
name as holup shows it (`ollama://llama3.2:1b`), so a renamed blob in a store keeps it. The
evidence is the finding's location (a metadata key, tensor or template name) when it has one,
else its message. Byte offsets, severities and the order of findings are not part of it, so
unrelated changes to a file do not make old findings look new. Two identical findings are two
entries; a scan with more of them than the baseline holds reports the extras as new.
"""

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from holup import __version__
from holup.engine import ScanResult
from holup.findings import Finding
from holup.remote import is_remote
from holup.stores import is_store

FORMAT = "holup-baseline"
VERSION = 1
DEFAULT_FILE = "holup-baseline.json"


class BaselineError(ValueError):
    """The baseline file is unreadable or invalid. The message names the file."""


@dataclass(frozen=True)
class BaselineEntry:
    fingerprint: str
    file: str
    rule_id: str
    severity: str
    message: str
    location: str | None = None

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.file, self.rule_id, self.fingerprint, self.message)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "fingerprint": self.fingerprint,
            "file": self.file,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
        }
        if self.location is not None:
            out["location"] = self.location
        return out


@dataclass
class Baseline:
    path: str  # as the user named it, for messages
    root: Path  # file identities are relative to this directory
    entries: list[BaselineEntry] = field(default_factory=list)


def identity(path: str, root: Path) -> str:
    """The stable name of a scanned file: a store or URL name as is, a local path relative to
    `root` (absolute if it lies outside), always with forward slashes."""
    if is_remote(path) or is_store(path):
        return path
    target = Path(os.path.abspath(path))
    resolved = target.parent.resolve() / target.name  # follow directory links, not the file's
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def fingerprint(finding: Finding, file: str) -> str:
    """Stable across offsets and ordering; see the module docstring."""
    evidence = finding.location if finding.location else finding.message
    raw = "\0".join((finding.rule_id, file, evidence))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def entry_for(finding: Finding, file: str) -> BaselineEntry:
    return BaselineEntry(
        fingerprint(finding, file),
        file,
        finding.rule_id,
        finding.severity.label,
        finding.message,
        finding.location,
    )


def entries_from(results: list[ScanResult], root: Path) -> list[BaselineEntry]:
    """The baseline entries for the findings in these results, sorted."""
    found = [
        entry_for(f, identity(r.path, root)) for r in results for f in (*r.findings, *r.baselined)
    ]
    return sorted(found, key=BaselineEntry.sort_key)


def updated_entries(baseline: Baseline, results: list[ScanResult]) -> list[BaselineEntry]:
    """The baseline after accepting everything these results show: current findings for the
    scanned files, and the old entries of files that were not scanned this time."""
    scanned = {identity(r.path, baseline.root) for r in results}
    kept = [e for e in baseline.entries if e.file not in scanned]
    return sorted(kept + entries_from(results, baseline.root), key=BaselineEntry.sort_key)


def write_baseline(path: str | Path, entries: list[BaselineEntry], overwrite: bool = True) -> None:
    """Write the file. Raises FileExistsError (when not overwriting) or OSError."""
    with open(path, "w" if overwrite else "x", encoding="utf-8") as handle:
        handle.write(render_baseline(entries))


def render_baseline(entries: list[BaselineEntry]) -> str:
    lines = [
        "{",
        '  "tool": "holup",',
        f'  "format": "{FORMAT}",',
        f'  "version": {VERSION},',
        f'  "holup_version": "{__version__}",',
        '  "findings": [',
    ]
    body = [
        json.dumps(e.to_dict(), ensure_ascii=True)
        for e in sorted(entries, key=BaselineEntry.sort_key)
    ]
    lines += [f"    {text}{',' if n < len(body) else ''}" for n, text in enumerate(body, 1)]
    lines += ["  ]", "}"]
    return "\n".join(lines) + "\n"


def parse_baseline(text: str, path: str, root: Path) -> Baseline:
    """Raises BaselineError naming the file."""
    try:
        document = json.loads(text)
    except ValueError as exc:
        raise BaselineError(f"{path}: not valid JSON: {exc}") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise BaselineError(
            f"{path}: not a holup baseline (write one with `holup baseline create`)"
        )
    if document.get("version") != VERSION:
        raise BaselineError(
            f"{path}: baseline version {document.get('version')!r} is not supported "
            f"(this holup reads version {VERSION})"
        )
    items = document.get("findings")
    if not isinstance(items, list):
        raise BaselineError(f"{path}: findings: expected a list")
    entries: list[BaselineEntry] = []
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise BaselineError(f"{path}: findings[{number}]: expected an object")
        values: dict[str, str | None] = {}
        for key in ("fingerprint", "file", "rule_id", "severity", "message"):
            if not isinstance(item.get(key), str):
                raise BaselineError(f"{path}: findings[{number}].{key}: expected a string")
            values[key] = item[key]
        location = item.get("location")
        if location is not None and not isinstance(location, str):
            raise BaselineError(f"{path}: findings[{number}].location: expected a string")
        entries.append(BaselineEntry(**values, location=location))  # type: ignore[arg-type]
    return Baseline(path, root, entries)


def load_baseline(path: str | Path) -> Baseline:
    """Read a baseline file. Raises BaselineError."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BaselineError(
            f"{path}: cannot read baseline: {getattr(exc, 'strerror', None) or exc}"
        ) from None
    return parse_baseline(text, str(path), file.resolve().parent)


def resolve_baseline(baseline: "Baseline | str | Path | None") -> Baseline | None:
    if baseline is None or isinstance(baseline, Baseline):
        return baseline
    return load_baseline(baseline)


def apply_baseline(baseline: Baseline, results: list[ScanResult]) -> None:
    """Split each result's findings into new (kept in `findings`) and known (`baselined`), and
    record the baseline entries for these files that no longer match as `fixed`. In place."""
    remaining: dict[str, list[BaselineEntry]] = defaultdict(list)
    for entry in baseline.entries:
        remaining[entry.fingerprint].append(entry)
    owners: dict[str, ScanResult] = {}
    for result in results:
        file = identity(result.path, baseline.root)
        owners.setdefault(file, result)
        new: list[Finding] = []
        for finding in result.findings:
            pool = remaining.get(fingerprint(finding, file))
            if pool:
                pool.pop()
                result.baselined.append(finding)
            else:
                new.append(finding)
        result.findings = new
        result.baseline_applied = True
    for pool in remaining.values():
        for entry in pool:
            if entry.file in owners:
                owners[entry.file].fixed.append(entry)
    for result in results:
        result.fixed.sort(key=BaselineEntry.sort_key)


def without_fixed(baseline: Baseline, results: list[ScanResult]) -> list[BaselineEntry]:
    """The baseline's entries minus the ones `apply_baseline` found fixed. New findings are
    not added, so this prunes a baseline without accepting anything new."""
    gone = [e for r in results for e in r.fixed]
    kept = list(baseline.entries)
    for entry in gone:
        kept.remove(entry)
    return sorted(kept, key=BaselineEntry.sort_key)
