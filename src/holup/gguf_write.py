"""Writing GGUF files: value encoding, header pieces and a whole-file writer.

`holup sanitize` uses the encoders to rewrite single values and the header helpers to lay out a
new file. `write_gguf` builds a complete small file and is what the tests use to cross-check the
reader. Only little-endian GGUF versions 2 and 3 are written.
"""

import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import BinaryIO

from holup.gguf import _SCALARS, ARRAY, BOOL, DEFAULT_ALIGNMENT, MAGIC, STRING, ArrayValue

HEADER_BYTES = 24  # magic, version, tensor count, metadata count


def align_up(value: int, alignment: int) -> int:
    return value + (-value) % alignment


def pack_string(value: str | bytes) -> bytes:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def pack_value(vtype: int, value: object) -> bytes:
    """Encode one value. An array is `(element type, items)` or a kept-whole `ArrayValue`."""
    if vtype == STRING:
        if not isinstance(value, str | bytes):
            raise TypeError("a string value must be str or bytes")
        return pack_string(value)
    if vtype == ARRAY:
        if isinstance(value, ArrayValue):
            if value.items is None:
                raise ValueError("the array's items were not kept")
            value = (value.elem_type, value.items)
        elem_type, items = value  # type: ignore[misc]
        body = b"".join(pack_value(elem_type, item) for item in items)
        return struct.pack("<IQ", elem_type, len(items)) + body
    scalar = _SCALARS.get(vtype)
    if scalar is None:
        raise ValueError(f"unknown value type {vtype}")
    return struct.pack("<" + scalar[0], int(value) if vtype == BOOL else value)  # type: ignore[call-overload,arg-type]


def pack_entry(key: str | bytes, vtype: int, value: object) -> bytes:
    return pack_string(key) + struct.pack("<I", vtype) + pack_value(vtype, value)


def pack_header(version: int, tensor_count: int, kv_count: int) -> bytes:
    return MAGIC + struct.pack("<IQQ", version, tensor_count, kv_count)


def pack_tensor_info(name: str | bytes, dims: Sequence[int], ggml_type: int, offset: int) -> bytes:
    head = pack_string(name) + struct.pack("<I", len(dims))
    return (
        head + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ggml_type, offset)
    )


@dataclass(frozen=True)
class TensorData:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    data: bytes


def write_gguf(
    out: BinaryIO,
    metadata: Sequence[tuple[str, int, object]],
    tensors: Sequence[TensorData] = (),
    *,
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
) -> None:
    """Write a complete file: (key, type, value) entries in order, tensors packed and aligned."""
    head = bytearray(pack_header(version, len(tensors), len(metadata)))
    for key, vtype, value in metadata:
        head += pack_entry(key, vtype, value)
    offset = 0
    for tensor in tensors:
        head += pack_tensor_info(tensor.name, tensor.dims, tensor.ggml_type, offset)
        offset = align_up(offset + len(tensor.data), alignment)
    out.write(head)
    out.write(bytes(align_up(len(head), alignment) - len(head)))
    for tensor in tensors:
        out.write(tensor.data)
        out.write(bytes(align_up(len(tensor.data), alignment) - len(tensor.data)))
