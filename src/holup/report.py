"""Renderers for scan results: text for people, JSON, SARIF 2.1.0, GitLab SAST, JUnit XML,
Markdown and JSON Lines for machines."""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from holup import __version__, adapters
from holup.engine import ScanResult
from holup.findings import Finding, Severity
from holup.fingerprints import identity_dict
from holup.pipeline import ScanError
from holup.remote import human_size, is_remote
from holup.report_common import Threshold, no_threshold
from holup.report_gitlab import render_gitlab
from holup.report_jsonl import render_jsonl
from holup.report_junit import render_junit
from holup.report_markdown import render_markdown
from holup.rules import ALL_RULES
from holup.stores import is_store
from holup.suppress import SuppressedFinding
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
FORMATS = ("text", "json", "sarif", "gitlab", "junit", "markdown", "jsonl")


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
            lines.append("  no new findings" if result.baseline_applied else "  clean")
        for f in _ordered(result.findings):
            where = f" [{printable(f.location, 80)}]" if f.location else ""
            lines.append(f"  {f.rule_id} {f.severity.label:<8} {printable(f.message, 200)}{where}")
        if result.suppressed:
            lines.append(f"  ({result.suppressed} ignored by the ignore file)")
        for s in sorted(result.suppressions, key=lambda s: (s.finding.rule_id, s.finding.message)):
            lines.append(f"  suppressed {s.finding.rule_id}: {printable(s.reason, 200)}{_who(s)}")
        if result.baselined:
            lines.append(f"  ({len(result.baselined)} already in the baseline)")
        for entry in result.fixed:
            where = f" [{printable(entry.location, 80)}]" if entry.location else ""
            lines.append(f"  fixed since the baseline: {entry.rule_id}{where}")
    counts = _summary(results)
    total = sum(counts.values())
    parts = ", ".join(f"{counts[s.label]} {s.label}" for s in reversed(Severity) if counts[s.label])
    detail = f" ({parts})" if parts else ""
    plural = "file" if len(results) == 1 else "files"
    active = any(r.baseline_applied for r in results)
    kind = "new findings" if active else "findings"
    summary = f"{len(results)} {plural} scanned, {total} {kind}{detail}"
    if active:
        known = sum(len(r.baselined) for r in results)
        fixed = sum(len(r.fixed) for r in results)
        summary += f", {known} baselined, {fixed} fixed"
    suppressed = sum(len(r.suppressions) for r in results)
    if suppressed:
        summary += f", {suppressed} suppressed"
    lines.append(summary)
    return "\n".join(lines) + "\n"


def _who(s: SuppressedFinding) -> str:
    bits = [f"owner {printable(s.owner, 80)}"] if s.owner else []
    if s.expires:
        bits.append(f"expires {s.expires}")
    return f" ({', '.join(bits)})" if bits else ""


def _finding_dict(f: Finding) -> dict[str, object]:
    return {
        "rule_id": f.rule_id,
        "severity": f.severity.label,
        "category": f.category,
        "message": f.message,
        "location": f.location,
        "offset": f.offset,
    }


def _suppression_dict(s: SuppressedFinding) -> dict[str, object]:
    return {
        **_finding_dict(s.finding),
        "reason": s.reason,
        "owner": s.owner,
        "expires": s.expires.isoformat() if s.expires else None,
    }


def _file_dict(r: ScanResult) -> dict[str, object]:
    out: dict[str, object] = {
        "path": r.path,
        "size": r.gguf.size,
        "gguf_version": r.gguf.version,
        "chat_templates": [identity_dict(i) for i in r.identities],
        "findings": [_finding_dict(f) for f in _ordered(r.findings)],
        "suppressed": r.suppressed,
        "suppressions": [
            _suppression_dict(s)
            for s in sorted(r.suppressions, key=lambda s: (s.finding.rule_id, s.finding.message))
        ],
    }
    detail = adapters.summary(r.gguf)
    if detail is not None:
        out["kind"] = detail.pop("kind")
        out[str(out["kind"])] = detail
    if r.card_check is not None:
        from holup.cardcheck import check_dict

        out["card_check"] = check_dict(r.card_check)
    if r.baseline_applied:
        out["baselined"] = len(r.baselined)
        out["fixed"] = [e.to_dict() for e in r.fixed]
    return out


def render_json(results: list[ScanResult]) -> str:
    files = [_file_dict(r) for r in sorted(results, key=lambda r: r.path)]
    counts = _summary(results)
    summary: dict[str, object] = {
        "files": len(results),
        "findings": sum(counts.values()),
        "by_severity": {s.label: counts[s.label] for s in reversed(Severity)},
    }
    if any(r.suppressions for r in results):
        summary["suppressions"] = sum(len(r.suppressions) for r in results)
    if any(r.baseline_applied for r in results):
        summary["baseline"] = {
            "new": summary["findings"],
            "baselined": sum(len(r.baselined) for r in results),
            "fixed": sum(len(r.fixed) for r in results),
        }
    document = {"tool": "holup", "version": __version__, "files": files, "summary": summary}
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


def _sarif_result(
    path: str,
    rule_id: str,
    severity: Severity,
    message: str,
    location: str | None,
    offset: int | None,
    state: str | None = None,
    suppression: SuppressedFinding | None = None,
) -> dict[str, object]:
    index = {rule.id: i for i, rule in enumerate(ALL_RULES)}
    text = message if not location else f"{message} [{location}]"
    physical: dict[str, object] = {"artifactLocation": {"uri": _uri(path)}}
    if offset is not None:
        physical["region"] = {"byteOffset": offset, "byteLength": 1}
    out: dict[str, object] = {
        "ruleId": rule_id,
        "ruleIndex": index[rule_id],
        "level": SARIF_LEVEL[severity],
        "message": {"text": text},
        "locations": [{"physicalLocation": physical}],
    }
    if state is not None:
        out["baselineState"] = state
    if suppression is not None:
        out["suppressions"] = [
            {"kind": "external", "status": "accepted", "justification": suppression.reason}
        ]
    return out


def render_sarif(results: list[ScanResult]) -> str:
    sarif_results = []
    for result in sorted(results, key=lambda r: r.path):
        active = result.baseline_applied
        shown = [(f, "new" if active else None, None) for f in _ordered(result.findings)]
        shown += [(f, "unchanged", None) for f in _ordered(result.baselined)]
        shown += [
            (s.finding, None, s)
            for s in sorted(
                result.suppressions, key=lambda s: (s.finding.rule_id, s.finding.message)
            )
        ]
        for f, state, suppression in shown:
            sarif_results.append(
                _sarif_result(
                    result.path,
                    f.rule_id,
                    f.severity,
                    f.message,
                    f.location,
                    f.offset,
                    state,
                    suppression,
                )
            )
        for entry in result.fixed:
            sarif_results.append(
                _sarif_result(
                    result.path,
                    entry.rule_id,
                    Severity.parse(entry.severity),
                    entry.message,
                    entry.location,
                    None,
                    "absent",
                )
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


def render(
    results: list[ScanResult],
    fmt: str,
    errors: Sequence[ScanError] = (),
    threshold: Threshold = no_threshold,
    now: datetime | None = None,
) -> str:
    """Render a scan. `errors` (targets that could not be scanned) appear in the formats that
    have a place for them, and `threshold` gives each file's `--fail-on` limit for the formats
    that show a verdict (junit, markdown)."""
    if fmt == "gitlab":
        return render_gitlab(results, list(errors), now)
    if fmt == "junit":
        return render_junit(results, list(errors), threshold, now)
    if fmt == "markdown":
        return render_markdown(results, list(errors), threshold)
    if fmt == "jsonl":
        return render_jsonl(results, list(errors))
    renderers = {"text": render_text, "json": render_json, "sarif": render_sarif}
    return renderers[fmt](results)
