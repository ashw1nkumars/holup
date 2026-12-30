"""JSON Lines for log pipelines: one object per finding and one per file that could not be read.

`json.dumps` with `ensure_ascii` escapes newlines, U+2028 and every control character, so a
hostile string cannot start a second record.
"""

import json

from holup.engine import ScanResult
from holup.pipeline import ScanError
from holup.report_common import entries, fingerprints, results_in_order


def _line(record: dict[str, object]) -> str:
    return json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"


def render_jsonl(results: list[ScanResult], errors: list[ScanError]) -> str:
    lines: list[str] = []
    for result in results_in_order(results):
        found = entries(result)
        for entry, print_ in zip(found, fingerprints(result, found), strict=True):
            f = entry.finding
            record: dict[str, object] = {
                "type": "finding",
                "state": entry.state,
                "file": result.path,
                "rule_id": f.rule_id,
                "severity": f.severity.label,
                "category": f.category,
                "message": f.message,
                "location": f.location,
                "offset": f.offset,
                "fingerprint": print_,
            }
            if entry.suppression is not None:
                s = entry.suppression
                record["reason"] = s.reason
                record["owner"] = s.owner
                record["expires"] = s.expires.isoformat() if s.expires else None
            lines.append(_line(record))
        for fixed in result.fixed:
            lines.append(_line({"type": "fixed", **fixed.to_dict()}))
    for error in errors:
        lines.append(_line({"type": "error", "target": error.target, "message": error.message}))
    return "".join(lines)
