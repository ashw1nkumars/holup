"""A defensive safetensors reader.

The format is an 8-byte little-endian header length, a UTF-8 JSON header and then the tensor
data. The header maps each tensor name to its dtype, shape and `data_offsets` (relative to the
end of the header) and may hold a `__metadata__` object of strings. The limits follow the
reference implementation (huggingface/safetensors): a header of at most 100 MB, the dtypes it
knows, contiguous offsets starting at zero, and no bytes after the last tensor.

Only the header is read. The result is a `GGUFFile` with `format == "safetensors"`, so the
byte sources, the payload rules and the reports work unchanged.
"""

import json
import struct

from holup.gguf import (
    MAGIC,
    ByteSource,
    GGUFFile,
    Limits,
    MetaEntry,
    Problem,
    TensorInfo,
    parse_source,
)

FORMAT = "safetensors"
EXTENSION = ".safetensors"
MAX_HEADER_BYTES = 100_000_000
MAX_USIZE = 2**64 - 1
METADATA_KEY = "__metadata__"
_STRING = 8  # the GGUF string type id, reused for __metadata__ values

# dtype name -> bits per element
DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "F64": 64,
    "I64": 64,
    "U64": 64,
}

# Problem kinds recorded by the reader.
LENGTH = "st_header_length"
JSON_BAD = "st_json"
DUPLICATE = "st_duplicate"


def looks_like(head: bytes, size: int, name: str | None) -> bool:
    """Is this a safetensors file? By the .safetensors extension, or by a plausible header
    length followed by the opening brace of the JSON header. Never true for a GGUF magic."""
    if head[:4] == MAGIC:
        return False
    if name is not None and name.lower().endswith(EXTENSION):
        return True
    if len(head) < 9 or head[8:9] != b"{":
        return False
    (length,) = struct.unpack_from("<Q", head, 0)
    return 0 < length <= MAX_HEADER_BYTES and length <= size - 8


def parse_any_source(
    source: ByteSource, limits: Limits | None = None, name: str | None = None
) -> GGUFFile:
    """Parse a GGUF or safetensors file, picking the format by magic or extension."""
    head = b""
    if source.size:
        head = bytes(memoryview(source.read(0, min(16, source.size)))[:16])
    if looks_like(head, source.size, name):
        return parse_safetensors(source, limits, name)
    return parse_source(source, limits, name)


def _unique_pairs(found: list[str]):
    def hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen:
                found.append(key)
            seen.add(key)
        return dict(pairs)

    return hook


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def parse_safetensors(
    source: ByteSource, limits: Limits | None = None, name: str | None = None
) -> GGUFFile:
    """Read the header of a safetensors file. May raise NeedMoreData or OSError like
    `parse_source`."""
    limits = limits or Limits()
    out = GGUFFile(size=source.size, path=name, format=FORMAT, alignment=1)

    def problem(kind: str, message: str, offset: int = 0) -> GGUFFile:
        out.problems.append(Problem(kind, message, offset))
        return out

    if source.size < 8:
        return problem(LENGTH, "file is too small to hold a safetensors header length")
    (length,) = struct.unpack_from("<Q", bytes(memoryview(source.read(0, 8))[:8]))
    if length > MAX_HEADER_BYTES:
        return problem(LENGTH, f"header length {length} is over the 100000000 byte limit")
    if length > source.size - 8:
        msg = f"header length {length} reaches past the end of the {source.size} byte file"
        return problem(LENGTH, msg)
    raw = bytes(memoryview(source.read(0, 8 + length))[8 : 8 + length])
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return problem(JSON_BAD, "the header is not valid UTF-8", 8)
    duplicates: list[str] = []
    try:
        document = json.loads(text, object_pairs_hook=_unique_pairs(duplicates))
    except (ValueError, RecursionError) as exc:
        return problem(JSON_BAD, f"the header is not valid JSON ({type(exc).__name__})", 8)
    if not isinstance(document, dict):
        return problem(JSON_BAD, "the header is not a JSON object", 8)
    for key in dict.fromkeys(duplicates):
        out.problems.append(Problem(DUPLICATE, f"key {key!r} appears more than once", 8))
    broken = False
    meta = document.pop(METADATA_KEY, None)
    if meta is not None:
        if isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()):
            out.metadata = [MetaEntry(k, _STRING, v, 8) for k, v in meta.items()]
        else:
            broken = True
            problem(JSON_BAD, "__metadata__ is not an object of strings", 8)
    if len(document) > limits.max_tensors:
        return problem(LENGTH, f"{len(document)} tensors is more than the limit", 8)
    for tensor, info in document.items():
        shape = info.get("shape") if isinstance(info, dict) else None
        spans = info.get("data_offsets") if isinstance(info, dict) else None
        dtype = info.get("dtype") if isinstance(info, dict) else None
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(_count(d) for d in shape)
            or not isinstance(spans, list)
            or len(spans) != 2
            or not all(_count(o) for o in spans)
        ):
            broken = True
            problem(
                JSON_BAD,
                f"tensor {tensor!r} needs a dtype string, a shape list and two data_offsets",
                8,
            )
            continue
        out.tensors.append(TensorInfo(tensor, tuple(shape), -1, spans[0], 8, dtype, spans[1]))
    out.tensor_count = len(out.tensors)
    out.kv_count = len(out.metadata)
    if not broken:
        out.info_end = out.data_start = 8 + length
    return out
