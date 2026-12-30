"""A compact Markdown summary for pull request comments and `$GITHUB_STEP_SUMMARY`.

Every string that came from a model file, a path or a policy is put in a code span, where
Markdown, HTML, links, images, mentions and bare URLs are not interpreted, after control and
invisible characters are made visible. Text written here (rule ids, severities, counts) is
fixed.
"""

import re

from holup.engine import ScanResult
from holup.findings import Severity
from holup.pipeline import ScanError
from holup.report_common import (
    Threshold,
    entries,
    fails_at,
    results_in_order,
    severity_counts,
)
from holup.textutil import plain_text, printable

MAX_LISTED = 100  # findings written out; a pull request comment holds 65536 characters
MAX_TEXT = 300
_TICKS = re.compile(r"`+")


def code(text: str, limit: int = MAX_TEXT, table: bool = False) -> str:
    """Untrusted text as an inline code span on one line."""
    flat = printable(plain_text(text), limit)
    if table:
        flat = flat.replace("|", "\\u007c")
    longest = max((len(run) for run in _TICKS.findall(flat)), default=0)
    fence = "`" * (longest + 1)
    return f"{fence} {flat} {fence}"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def render_markdown(
    results: list[ScanResult], errors: list[ScanError], threshold: Threshold
) -> str:
    ordered = list(results_in_order(results))
    new = [f for r in ordered for f in r.findings]
    blocked = [r for r in ordered if fails_at(r, threshold(r))]
    if errors:
        verdict = "error"
    elif blocked:
        verdict = "fail"
    else:
        verdict = "pass"
    counts = severity_counts(new)
    parts = ", ".join(f"{n} {s.label}" for s, n in counts.items() if n)
    active = any(r.baseline_applied for r in ordered)
    kind = "new finding" if active else "finding"
    headline = f"{_plural(len(new), kind)} in {_plural(len(ordered), 'file')}"
    if parts:
        headline += f" ({parts})"
    lines = ["### holup scan", "", f"**Verdict: {verdict}.** {headline}."]
    notes = []
    if active:
        notes.append(f"{sum(len(r.baselined) for r in ordered)} baselined")
        notes.append(f"{sum(len(r.fixed) for r in ordered)} fixed since the baseline")
    if any(r.suppressions for r in ordered):
        notes.append(f"{sum(len(r.suppressions) for r in ordered)} suppressed")
    if notes:
        lines.append(", ".join(notes).capitalize() + ".")
    if blocked:
        lines.append(
            f"Failing: {_plural(len(blocked), 'file')} with a finding at or above its limit."
        )
    lines.append("")
    if ordered:
        lines += [
            "| File | Critical | High | Medium | Low | Info |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for result in ordered:
            per = severity_counts(result.findings)
            cells = " | ".join(str(per[s]) for s in sorted(Severity, reverse=True))
            lines.append(f"| {code(result.path, 120, table=True)} | {cells} |")
        lines.append("")
    listed = 0
    skipped = 0
    for result in ordered:
        shown = [e for e in entries(result) if e.state != "baselined"]
        if not shown and not result.fixed:
            continue
        lines.append(f"- {code(result.path, 120)}")
        for entry in shown:
            if listed >= MAX_LISTED:
                skipped += 1
                continue
            listed += 1
            f = entry.finding
            where = f" at {code(f.location, 80)}" if f.location else ""
            text = f"  - **{f.severity.label}** {f.rule_id}: {code(f.message)}{where}"
            if entry.suppression is not None:
                text += f" (suppressed: {code(entry.suppression.reason)})"
            lines.append(text)
        for fixed in result.fixed:
            where = f" at {code(fixed.location, 80)}" if fixed.location else ""
            lines.append(f"  - fixed since the baseline: {fixed.rule_id}{where}")
    if skipped:
        lines.append(f"- {skipped} more not listed. Use `--format json` for the full list.")
    if errors:
        lines += ["", "**Not scanned**", ""]
        lines += [f"- {code(e.target, 120)}: {code(e.message)}" for e in errors]
    return "\n".join(lines).rstrip("\n") + "\n"
