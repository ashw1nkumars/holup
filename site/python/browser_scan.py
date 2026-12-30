"""The one function the site worker calls inside Pyodide. The scan itself is holup's.

`scan(prefix, size, name)` parses the bytes in hand with holup's reader. It answers with JSON:
`{"more": N}` when the parser needs bytes up to offset N, `{"tail": [[start, end], ...]}` when
the file has bytes no tensor claims and the page should fetch those ranges for the payload rules,
or the report document that `holup scan --format json` would write, plus the tensor and key
counts the report omits. To answer a "tail" request, call `scan` again with `tail_starts` (the
start of each range) and `tail_chunks` (its bytes); a range that is missing is reported as not
inspected.
"""

import json

from holup.engine import ScanResult, analyze
from holup.gguf import NeedMoreData, PrefixSource, parse_source
from holup.payload import unclaimed_regions
from holup.pipeline import add_offline_provenance
from holup.remote import DEFAULT_TAIL_BYTES
from holup.report import render_json
from holup.rules.payload import inspect_payload, plan_regions, planned_ranges


class _Chunks:
    """Byte ranges the page fetched, served to the payload rules."""

    def __init__(self, starts: list[int], chunks: list[bytes]) -> None:
        self.pieces = list(zip(starts, chunks, strict=False))

    def read_range(self, start: int, end: int) -> bytes:
        for first, data in self.pieces:
            if first <= start and end <= first + len(data):
                return data[start - first : end - first]
        raise OSError("the page did not fetch that range")


def _bytes(value: object) -> bytes:
    to_bytes = getattr(value, "to_bytes", None)  # a JS Uint8Array arrives as a JsProxy
    return to_bytes() if callable(to_bytes) else bytes(value)  # type: ignore[call-overload]


def scan(
    prefix: object,
    size: int,
    name: str,
    tail_starts: object = None,
    tail_chunks: object = None,
) -> str:
    data = _bytes(prefix)
    source = PrefixSource(data, size)
    try:
        gguf = parse_source(source, None, name)
    except NeedMoreData as more:
        return json.dumps({"more": more.end_offset})
    budget = DEFAULT_TAIL_BYTES
    wanted = planned_ranges(plan_regions(unclaimed_regions(gguf), budget))
    ranges = None
    if wanted:
        if tail_starts is None or tail_chunks is None:
            return json.dumps({"tail": [list(r) for r in wanted]})
        ranges = _Chunks([int(x) for x in tail_starts], [_bytes(c) for c in tail_chunks])  # type: ignore[attr-defined]
    payload = inspect_payload(gguf, source, ranges, budget)
    result = ScanResult(name, gguf, analyze(gguf, payload))
    add_offline_provenance(result, None)
    return json.dumps(
        {
            "report": json.loads(render_json([result])),
            "tensors": gguf.tensor_count,
            "keys": gguf.kv_count,
        }
    )
