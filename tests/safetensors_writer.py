"""Build synthetic safetensors files for the tests."""

import json
import struct

OK_HEADER: dict = {
    "__metadata__": {"format": "pt"},
    "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    "b": {"dtype": "U8", "shape": [4], "data_offsets": [16, 20]},
}


def build_raw(header: bytes, data: bytes, length: int | None = None) -> bytes:
    return struct.pack("<Q", len(header) if length is None else length) + header + data


def build(header: dict, data: bytes, pad: bool = True) -> bytes:
    raw = json.dumps(header).encode()
    if pad:
        raw += b" " * (-len(raw) % 8)
    return build_raw(raw, data)


def valid_file() -> bytes:
    return build(OK_HEADER, bytes(range(20)))
