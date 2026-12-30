"""The one function the site worker calls inside Pyodide. The scan itself is holup's.

`scan(prefix, size, name)` parses the bytes in hand with holup's reader. It answers with JSON:
`{"more": N}` when the parser needs bytes up to offset N, or the report document that
`holup scan --format json` would write, plus the tensor and key counts the report omits.
"""

import json

from holup.engine import ScanResult, analyze
from holup.gguf import NeedMoreData, PrefixSource, parse_source
from holup.report import render_json


def scan(prefix: object, size: int, name: str) -> str:
    to_bytes = getattr(prefix, "to_bytes", None)  # a JS Uint8Array arrives as a JsProxy
    data = to_bytes() if callable(to_bytes) else bytes(prefix)  # type: ignore[call-overload]
    try:
        gguf = parse_source(PrefixSource(data, size), None, name)
    except NeedMoreData as more:
        return json.dumps({"more": more.end_offset})
    result = ScanResult(name, gguf, analyze(gguf))
    return json.dumps(
        {
            "report": json.loads(render_json([result])),
            "tensors": gguf.tensor_count,
            "keys": gguf.kv_count,
        }
    )
