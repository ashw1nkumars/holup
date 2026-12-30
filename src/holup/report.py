"""Renderers for scan results: text for people, JSON and SARIF 2.1.0 for machines."""

import json
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from holup import __version__
from holup.engine import ScanResult
from holup.findings import Finding, Severity
from holup.remote import human_size, is_remote
from holup.rules import ALL_RULES
from holup.stores import is_store
from holup.textutil import printable

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_LEVEL = {
    Severity.INFO: "note",
    Severity.LOW: "note",
    Severity.MEDIUM: "warning",
    Severity.HIGH: "error",
    Severity.CRITICAL: "error",
}
# GitHub code scanning reads this property to rank alerts.
SECURITY_SEVERITY = {
    Severity.INFO: "0.0",
    Severity.LOW: "3.0",
    Severity.MEDIUM: "5.5",
    Severity.HIGH: "8.0",
    Severity.CRITICAL: "9.5",
}
FORMATS = ("text", "json", "sarif")


def _ordered(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: (-f.severity, f.rule_id, f.offset or 0, f.message))


def _summary(results: list[ScanResult]) -> Counter[str]:
    return Counter(f.severity.label for r in results for f in r.findings)


def render_text(results: list[ScanResult]) -> str:
    lines: list[str] = []
    for result in sorted(results, key=lambda r: r.path):
        lines.append(printable(result.path, 200))
        if result.fetched is not None:
            tail = (
                f", {human_size(result.tail_fetched)} of it to inspect unclaimed bytes"
                if result.tail_fetched
                else ""
            )
            lines.append(
                f"  fetched {human_size(result.fetched)} of {human_size(result.gguf.size)}{tail}"
            )
        if not result.findings:
            lines.append("  clean")
        for f in _ordered(result.findings):
            where = f" [{printable(f.location, 80)}]" if f.location else ""
            lines.append(f"  {f.rule_id} {f.severity.label:<8} {printable(f.message, 200)}{where}")
        if result.suppressed:
            lines.append(f"  ({result.suppressed} ignored by the ignore file)")
    counts = _summary(results)
    total = sum(counts.values())
    parts = ", ".join(f"{counts[s.label]} {s.label}" for s in reversed(Severity) if counts[s.label])
    detail = f" ({parts})" if parts else ""
    plural = "file" if len(results) == 1 else "files"
    lines.append(f"{len(results)} {plural} scanned, {total} findings{detail}")
    return "\n".join(lines) + "\n"


def _finding_dict(f: Finding) -> dict[str, object]:
    return {
        "rule_id": f.rule_id,
        "severity": f.severity.label,
        "category": f.category,
        "message": f.message,
        "location": f.location,
        "offset": f.offset,
    }


def render_json(results: list[ScanResult]) -> str:
    files = [
        {
            "path": r.path,
            "size": r.gguf.size,
            "gguf_version": r.gguf.version,
            "findings": [_finding_dict(f) for f in _ordered(r.findings)],
            "suppressed": r.suppressed,
        }
        for r in sorted(results, key=lambda r: r.path)
    ]
    counts = _summary(results)
    document = {
        "tool": "holup",
        "version": __version__,
        "files": files,
        "summary": {
            "files": len(results),
            "findings": sum(counts.values()),
            "by_severity": {s.label: counts[s.label] for s in reversed(Severity)},
        },
    }
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"


def _uri(path: str) -> str:
    if is_remote(path) or is_store(path):
        return path
    target = Path(path)
    if target.is_absolute():
        return target.as_uri()
    return quote(target.as_posix())


def _sarif_rules() -> list[dict[str, object]]:
    return [
        {
            "id": rule.id,
            "name": rule.title,
            "shortDescription": {"text": rule.title},
            "fullDescription": {"text": rule.rationale},
            "defaultConfiguration": {"level": SARIF_LEVEL[rule.severity]},
            "properties": {
                "category": rule.category,
                "security-severity": SECURITY_SEVERITY[rule.severity],
            },
        }
        for rule in ALL_RULES
    ]


def render_sarif(results: list[ScanResult]) -> str:
    index = {rule.id: i for i, rule in enumerate(ALL_RULES)}
    sarif_results = []
    for result in sorted(results, key=lambda r: r.path):
        for f in _ordered(result.findings):
            text = f.message if not f.location else f"{f.message} [{f.location}]"
            physical: dict[str, object] = {"artifactLocation": {"uri": _uri(result.path)}}
            if f.offset is not None:
                physical["region"] = {"byteOffset": f.offset, "byteLength": 1}
            sarif_results.append(
                {
                    "ruleId": f.rule_id,
                    "ruleIndex": index[f.rule_id],
                    "level": SARIF_LEVEL[f.severity],
                    "message": {"text": text},
                    "locations": [{"physicalLocation": physical}],
                }
            )
    document = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "holup",
                        "version": __version__,
                        "rules": _sarif_rules(),
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"


def render(results: list[ScanResult], fmt: str) -> str:
    renderers = {"text": render_text, "json": render_json, "sarif": render_sarif}
    return renderers[fmt](results)
