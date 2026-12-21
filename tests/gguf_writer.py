"""A small GGUF writer for tests. It can write valid files and, through its overrides, broken ones.

Values are (type id, python value) pairs so a test can lie about types on purpose.
"""

import struct
from dataclasses import dataclass

from holup.ggml_types import tensor_nbytes

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_FMT = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "B"}
_FMT |= {U64: "Q", I64: "q", F64: "d"}

Value = tuple[int, object]


def string(value: str | bytes) -> bytes:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def encode_value(vtype: int, value: object) -> bytes:
    if vtype == STR:
        assert isinstance(value, str | bytes)
        return string(value)
    if vtype == ARR:
        elem_type, items = value  # type: ignore[misc]
        body = b"".join(encode_value(elem_type, item) for item in items)
        return struct.pack("<IQ", elem_type, len(items)) + body
    return struct.pack("<" + _FMT[vtype], value)


def s(value: str | bytes) -> Value:
    return (STR, value)


def u32(value: int) -> Value:
    return (U32, value)


def arr(elem_type: int, items: list) -> Value:
    return (ARR, (elem_type, items))


@dataclass
class Tensor:
    name: str
    dims: tuple[int, ...]
    ggml_type: int = 0
    data: bytes | None = None  # default: zeros of the right size
    offset: int | None = None  # default: packed after the previous tensor, aligned


def build(
    metadata: list[tuple[str | bytes, Value]] | None = None,
    tensors: list[Tensor] | None = None,
    *,
    version: int = 3,
    magic: bytes = b"GGUF",
    alignment: int = 32,
    kv_count: int | None = None,
    tensor_count: int | None = None,
    trailing: bytes = b"",
    pad_data: bool = True,
) -> bytes:
    metadata = metadata or []
    tensors = tensors or []
    out = bytearray(magic)
    out += struct.pack("<I", version)
    out += struct.pack("<QQ", len(tensors) if tensor_count is None else tensor_count, 0)
    kv_at = len(out) - 8
    for key, (vtype, value) in metadata:
        out += string(key) + struct.pack("<I", vtype) + encode_value(vtype, value)
    struct.pack_into("<Q", out, kv_at, len(metadata) if kv_count is None else kv_count)

    blobs: list[bytes] = []
    cursor = 0
    for tensor in tensors:
        size = tensor_nbytes(tensor.ggml_type, tensor.dims) or 0
        data = tensor.data if tensor.data is not None else bytes(size)
        offset = tensor.offset if tensor.offset is not None else cursor
        out += string(tensor.name) + struct.pack("<I", len(tensor.dims))
        out += b"".join(struct.pack("<Q", d) for d in tensor.dims)
        out += struct.pack("<IQ", tensor.ggml_type, offset)
        blobs.append(data)
        cursor = -(-(offset + len(data)) // alignment) * alignment
    if pad_data:
        out += bytes(-len(out) % alignment)
    for data in blobs:
        out += data + bytes(-len(data) % alignment)
    return bytes(out) + trailing


def valid_model() -> bytes:
    """A tiny well-formed model: two tensors, a handful of standard keys."""
    meta: list[tuple[str | bytes, Value]] = [
        ("general.architecture", s("llama")),
        ("general.name", s("tiny")),
        ("llama.context_length", u32(128)),
        ("tokenizer.ggml.tokens", arr(STR, ["<s>", "a", "b"])),
    ]
    tensors = [Tensor("token_embd.weight", (32, 4), 0), Tensor("blk.0.attn_q.weight", (32, 2), 8)]
    return build(meta, tensors)
