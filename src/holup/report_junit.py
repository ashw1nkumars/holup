"""JUnit XML: one `testsuite` per file, one `testcase` per finding.

A finding at or above the file's `--fail-on` limit is a `failure`; a lower one is a passing
case with its text in the suite's `system-out`. A baselined or suppressed finding is a
`skipped` case, so it is visible but never fails. A file with no findings has one passing case,
and a target that could not be scanned is a suite with one `error`. The document follows the
Ant JUnit schema (`testsuites` carries no attributes there) and `xs:token` names are one line.
"""

import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from holup.engine import ScanResult
from holup.findings import Finding, Severity
from holup.pipeline import ScanError
from holup.report_common import Entry, Threshold, entries, results_in_order
from holup.textutil import one_line, plain_text

MAX_MESSAGE = 500


def _case(suite: ET.Element, finding: Finding) -> ET.Element:
    where = finding.location or finding.message
    return ET.SubElement(
        suite,
        "testcase",
        name=f"{finding.rule_id} {one_line(where, 120)}",
        classname=f"holup.{finding.category}",
        time="0",
    )


def _detail(finding: Finding) -> str:
    lines = [f"severity: {finding.severity.label}", f"rule: {finding.rule_id}"]
    lines.append(f"message: {plain_text(finding.message, 2000)}")
    if finding.location:
        lines.append(f"location: {plain_text(finding.location, 500)}")
    if finding.offset is not None:
        lines.append(f"offset: {finding.offset}")
    return "\n".join(lines)


def _suite(
    index: int, name: str, stamp: str, cases: list[ET.Element], out: list[str], err: str = ""
) -> ET.Element:
    suite = ET.Element("testsuite")
    failures = sum(1 for c in cases if c.find("failure") is not None)
    errors = sum(1 for c in cases if c.find("error") is not None)
    skipped = sum(1 for c in cases if c.find("skipped") is not None)
    suite.set("id", str(index))
    suite.set("package", "holup")
    suite.set("name", one_line(name, 200) or "holup")
    suite.set("hostname", "localhost")
    suite.set("timestamp", stamp)
    suite.set("tests", str(len(cases)))
    suite.set("failures", str(failures))
    suite.set("errors", str(errors))
    suite.set("skipped", str(skipped))
    suite.set("time", "0")
    ET.SubElement(suite, "properties")
    suite.extend(cases)
    ET.SubElement(suite, "system-out").text = "\n".join(out)
    ET.SubElement(suite, "system-err").text = err
    return suite


def _file_suite(
    index: int, result: ScanResult, threshold: Severity | None, stamp: str
) -> ET.Element:
    detached = ET.Element("detached")
    notes: list[str] = []
    for entry in entries(result):
        case = _case(detached, entry.finding)
        _mark(case, entry, threshold, notes)
    for fixed in result.fixed:
        notes.append(
            f"fixed since the baseline: {fixed.rule_id} {plain_text(fixed.location or '')}"
        )
    if not len(detached):
        ET.SubElement(detached, "testcase", name="scan", classname="holup.scan", time="0")
    return _suite(index, result.path, stamp, list(detached), notes)


def _mark(case: ET.Element, entry: Entry, threshold: Severity | None, notes: list[str]) -> None:
    f = entry.finding
    if entry.state == "baselined":
        ET.SubElement(case, "skipped", message="baselined")
    elif entry.state == "suppressed":
        reason = plain_text(entry.suppression.reason if entry.suppression else "", MAX_MESSAGE)
        ET.SubElement(case, "skipped", message=f"suppressed: {reason}")
    elif threshold is not None and f.severity >= threshold:
        failure = ET.SubElement(
            case, "failure", message=plain_text(f.message, MAX_MESSAGE), type=f.rule_id
        )
        failure.text = _detail(f)
    else:
        notes.append(f"{f.rule_id} {f.severity.label}: {plain_text(f.message, MAX_MESSAGE)}")


def render_junit(
    results: list[ScanResult],
    errors: list[ScanError],
    threshold: Threshold,
    now: datetime | None = None,
) -> str:
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    root = ET.Element("testsuites")
    index = 0
    for result in results_in_order(results):
        root.append(_file_suite(index, result, threshold(result), stamp))
        index += 1
    for error in errors:
        case = ET.Element("testcase", name="scan", classname="holup.scan", time="0")
        node = ET.SubElement(
            case, "error", message=plain_text(error.message, MAX_MESSAGE), type="ScanError"
        )
        node.text = plain_text(error.message, 2000)
        root.append(_suite(index, error.target, stamp, [case], []))
        index += 1
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"
