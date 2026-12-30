"""GitLab SAST report, schema 15.2.5 (security-report-schemas).

Only new findings are listed: GitLab keeps its own state for each vulnerability, so a finding
the baseline absorbed or a `[[suppress]]` entry hid is left out, and the scan messages say how
many. Each finding has a stable `id` (a UUIDv5 of its baseline fingerprint) and a primary
identifier made from the same fingerprint, so GitLab tracks it across runs. Text from the model
file only appears in `description`, which GitLab renders as Markdown, as a code span.
"""

import json
import uuid
from datetime import UTC, datetime

from holup import __version__
from holup.engine import ScanResult
from holup.findings import Severity
from holup.pipeline import ScanError
from holup.report_common import entries, fingerprints, results_in_order
from holup.report_markdown import code
from holup.rules import ALL_RULES
from holup.textutil import plain_text, printable

SCHEMA_VERSION = "15.2.5"
SCHEMA_URL = (
    "https://gitlab.com/gitlab-org/security-products/security-report-schemas/-/raw/"
    f"v{SCHEMA_VERSION}/dist/sast-report-format.json"
)
PROJECT_URL = "https://github.com/ashw1nkumars/holup"
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, PROJECT_URL)
SEVERITY = {
    Severity.INFO: "Info",
    Severity.LOW: "Low",
    Severity.MEDIUM: "Medium",
    Severity.HIGH: "High",
    Severity.CRITICAL: "Critical",
}
_RULES = {rule.id: rule for rule in ALL_RULES}


def _tool() -> dict[str, object]:
    return {
        "id": "holup",
        "name": "holup",
        "url": PROJECT_URL,
        "vendor": {"name": "holup"},
        "version": __version__,
    }


def render_gitlab(
    results: list[ScanResult], errors: list[ScanError], now: datetime | None = None
) -> str:
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    vulnerabilities: list[dict[str, object]] = []
    baselined = suppressed = 0
    for result in results_in_order(results):
        found = entries(result)
        baselined += sum(1 for e in found if e.state == "baselined")
        suppressed += sum(1 for e in found if e.state == "suppressed")
        for entry, print_ in zip(found, fingerprints(result, found), strict=True):
            if entry.state != "new":
                continue
            f = entry.finding
            rule = _RULES[f.rule_id]
            where = f" at {code(f.location, 80)}" if f.location else ""
            vulnerabilities.append(
                {
                    "id": str(uuid.uuid5(NAMESPACE, print_)),
                    "name": rule.title,
                    "description": f"{code(f.message)}{where}\n\n{plain_text(rule.rationale)}",
                    "severity": SEVERITY[f.severity],
                    "identifiers": [
                        {"type": "holup_finding", "name": f.rule_id, "value": print_},
                        {"type": "holup_rule", "name": rule.title, "value": f.rule_id},
                    ],
                    "location": {"file": printable(result.path, 500)},
                }
            )
    messages: list[dict[str, str]] = [
        {"level": "warn", "value": f"not scanned: {printable(e.message, 300)}"} for e in errors
    ]
    if baselined:
        messages.append({"level": "info", "value": f"{baselined} findings were in the baseline"})
    if suppressed:
        messages.append({"level": "info", "value": f"{suppressed} findings were suppressed"})
    scan: dict[str, object] = {
        "analyzer": _tool(),
        "scanner": _tool(),
        "type": "sast",
        "start_time": stamp,
        "end_time": stamp,
        "status": "failure" if errors else "success",
    }
    if messages:
        scan["messages"] = messages
    document = {
        "$schema": SCHEMA_URL,
        "version": SCHEMA_VERSION,
        "scan": scan,
        "vulnerabilities": vulnerabilities,
    }
    return json.dumps(document, indent=2, ensure_ascii=True) + "\n"
