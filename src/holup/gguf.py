"""A defensive GGUF reader.

It only reads the header, the metadata and the tensor table. Tensor data is never touched. Every
read is bounds-checked and every count is capped, so a hostile file yields `Problem` records and a
partial result instead of an exception or unbounded memory use.
"""

import hashlib
import mmap
import struct
from collections.abc import Buffer, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
ALIGNMENT_KEY = "general.alignment"
TOKENS_KEY = "tokenizer.ggml.tokens"
TOKEN_TYPE_KEY = "tokenizer.ggml.token_type"
FULL_ARRAY_KEYS = frozenset({TOKENS_KEY, TOKEN_TYPE_KEY})  # kept whole, up to a cap
MAX_SPEC_KEY_BYTES = 65535

STRING = 8
ARRAY = 9
# type id -> (struct format, width). Bool is read as an unsigned byte.
_SCALARS: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("B", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}
BOOL = 7
INTEGER_TYPES = frozenset({0, 1, 2, 3, 4, 5, 10, 11})

_MIN_KV_BYTES = 13  # empty key (8) + type (4) + one value byte
_MIN_TENSOR_BYTES = 24  # empty name (8) + n_dims (4) + type (4) + offset (8)


@dataclass(frozen=True)
class Limits:
    max_metadata_entries: int = 1_000_000
    max_tensors: int = 1_000_000
    max_string_bytes: int = 16 * 1024 * 1024
    max_array_length: int = 100_000_000
    max_array_depth: int = 4
    max_dims: int = 16
    keep_array_items: int = 256
    keep_token_items: int = 2_000_000  # cap for the arrays in FULL_ARRAY_KEYS


@dataclass(frozen=True)
class Problem:
    kind: str
    message: str
    offset: int


@dataclass(frozen=True)
class ArrayValue:
    elem_type: int
    length: int
    items: list | None  # kept only for short arrays
    prefix: bytes = b""  # first bytes of an 8-bit array, kept to recognise embedded files
    digest: str | None = None  # SHA-256 (hex) of the element bytes; None if not computable
    beyond_cap: bool = False  # items kept past `keep_array_items` (token arrays)
    data_offset: int | None = None  # file offset of the elements of an 8-bit array


@dataclass(frozen=True)
class MetaEntry:
    key: str
    value_type: int
    value: object  # int, float, bool, str, ArrayValue, or None when skipped as oversized
    offset: int


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int  # relative to the start of tensor data
    info_offset: int
    dtype: str | None = None  # safetensors only
    end: int | None = None  # safetensors only: end of the byte span, relative to tensor data


@dataclass
class GGUFFile:
    size: int
    path: str | None = None
    format: str = "gguf"  # "gguf" or "safetensors"
    version: int | None = None
    big_endian: bool = False
    tensor_count: int = 0
    kv_count: int = 0
    metadata: list[MetaEntry] = field(default_factory=list)
    tensors: list[TensorInfo] = field(default_factory=list)
    declared_alignment: int | None = None
    alignment: int = DEFAULT_ALIGNMENT
    info_end: int | None = None  # end of the tensor table, None if parsing stopped early
    data_start: int | None = None
    problems: list[Problem] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.info_end is not None

    def get(self, key: str, default: object = None) -> object:
        for entry in self.metadata:
            if entry.key == key:
                return entry.value
        return default


class _Stop(Exception):
    """Parsing cannot continue; the reason is already recorded as a Problem."""


class NeedMoreData(Exception):
    """A read fell beyond the bytes in hand but inside the file. Fetch up to `end_offset`."""

    def __init__(self, end_offset: int) -> None:
        super().__init__(f"need bytes up to offset {end_offset}")
        self.end_offset = end_offset


class ByteCapReached(OSError):
    """Parsing needs more bytes than the caller allows itself to fetch. Not a finding."""

    def __init__(self, needed: int, cap: int, size: int) -> None:
        super().__init__(f"parsing needs {needed} bytes of a {size} byte file, over the {cap} cap")
        self.needed = needed
        self.cap = cap
        self.size = size


class ByteSource(Protocol):
    """Where the reader gets bytes. The reader only ever asks for a prefix: offset 0.

    `size` is the true size of the file. `read(offset, n)` returns a buffer that starts at
    `offset` and holds at least `n` bytes (more is fine); `n` never reaches past `size`.
    """

    size: int

    def read(self, offset: int, n: int) -> Buffer: ...


class BufferSource:
    """A whole file already in memory: bytes, or a memory map."""

    def __init__(self, buf: Buffer) -> None:
        self.buf = buf
        self.size = len(memoryview(buf))

    def read(self, offset: int, n: int) -> memoryview:
        return memoryview(self.buf)[offset:]


class PrefixSource:
    """The first bytes of a file of known size. A read past them raises NeedMoreData."""

    def __init__(self, prefix: bytes, size: int) -> None:
        self.prefix = prefix
        self.size = size

    def read(self, offset: int, n: int) -> memoryview:
        if offset + n > len(self.prefix) and offset + n <= self.size:
            raise NeedMoreData(offset + n)
        return memoryview(self.prefix)[offset:]


class _Reader:
    def __init__(self, source: ByteSource, limits: Limits, out: GGUFFile) -> None:
        self.source = source
        self.size = source.size
        self.limits = limits
        self.out = out
        self.pos = 0
        self.skipped = 0  # oversized strings skipped, whose bytes may not be in hand
        # `buf` holds the first `avail` bytes of the file. A buffer source has them all, so the
        # hot path never calls into the source.
        if isinstance(source, BufferSource):
            self.buf: Buffer = source.buf
            self.avail = self.size
        else:
            self.buf = b""
            self.avail = 0

    def ensure(self, end: int) -> None:
        """Make bytes up to `end` readable. `end` is already known to be inside the file."""
        if end > self.avail:
            self.buf = self.source.read(0, end)
            self.avail = len(memoryview(self.buf))
            if self.avail < end:
                raise OSError("the byte source returned fewer bytes than asked for")

    def problem(self, kind: str, message: str, offset: int | None = None) -> None:
        at = self.pos if offset is None else offset
        self.out.problems.append(Problem(kind, message, at))

    def stop(self, kind: str, message: str, offset: int | None = None) -> _Stop:
        self.problem(kind, message, offset)
        return _Stop()

    def need(self, count: int, what: str) -> None:
        end = self.pos + count
        if count < 0 or end > self.size:
            raise self.stop("truncated", f"{what} runs past the end of the file")
        if end > self.avail:
            self.ensure(end)

    def unpack(self, fmt: str, width: int, what: str) -> int | float:
        self.need(width, what)
        (value,) = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += width
        return value

    def u32(self, what: str) -> int:
        return int(self.unpack("I", 4, what))

    def u64(self, what: str) -> int:
        return int(self.unpack("Q", 8, what))

    def string(self, what: str) -> str | None:
        start = self.pos
        length = self.u64(f"{what} length")
        if length > self.size - self.pos:
            raise self.stop("string_past_end", f"{what} claims {length} bytes", start)
        if length > self.limits.max_string_bytes:
            self.problem("oversized_string", f"{what} is {length} bytes", start)
            self.pos += length
            self.skipped += 1
            return None
        end = self.pos + length
        if end > self.avail:
            self.ensure(end)
        raw = bytes(memoryview(self.buf)[self.pos : end])
        self.pos = end
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            self.problem("invalid_utf8", f"{what} is not valid UTF-8", start)
            return raw.decode("utf-8", errors="replace")

    def value(self, vtype: int, depth: int, what: str, keep: int | None = None) -> object:
        if vtype == STRING:
            return self.string(what)
        if vtype == ARRAY:
            return self.array(depth, what, keep)
        scalar = _SCALARS.get(vtype)
        if scalar is None:
            raise self.stop("unknown_type", f"{what} has unknown value type {vtype}")
        value = self.unpack(scalar[0], scalar[1], what)
        return bool(value) if vtype == BOOL else value

    def digest(self, start: int, skipped: int) -> str | None:
        """SHA-256 of the bytes from `start` to the read position, without copying them."""
        if self.skipped != skipped or self.pos > self.avail:
            return None
        return hashlib.sha256(memoryview(self.buf)[start : self.pos]).hexdigest()

    def array(self, depth: int, what: str, keep: int | None = None) -> ArrayValue:
        if depth + 1 > self.limits.max_array_depth:
            raise self.stop("deep_array", f"{what} nests arrays more than the allowed depth")
        elem_type = self.u32(f"{what} element type")
        length = self.u64(f"{what} length")
        if elem_type not in _SCALARS and elem_type not in (STRING, ARRAY):
            raise self.stop("unknown_type", f"{what} has unknown element type {elem_type}")
        if length > self.limits.max_array_length:
            raise self.stop("absurd_count", f"{what} claims {length} elements")
        keep = self.limits.keep_array_items if keep is None else keep
        beyond = length > self.limits.keep_array_items
        start, skipped = self.pos, self.skipped
        items: list | None = []
        scalar = _SCALARS.get(elem_type)
        if scalar is not None:
            fmt, width = scalar
            self.need(length * width, f"{what} elements")
            if length <= keep:
                items = list(struct.unpack_from(f"<{length}{fmt}", self.buf, self.pos))
                if elem_type == BOOL:
                    items = [bool(x) for x in items]
            else:
                items = None
            prefix = b""
            data_offset = None
            if width == 1 and elem_type != BOOL:
                prefix = bytes(memoryview(self.buf)[self.pos : self.pos + min(length, 16)])
                data_offset = self.pos
            self.pos += length * width
            digest = self.digest(start, skipped)
            return ArrayValue(
                elem_type, length, items, prefix, digest, beyond and items is not None, data_offset
            )
        for index in range(length):
            element = self.value(elem_type, depth + 1, f"{what}[{index}]")
            if items is not None:
                if len(items) < keep:
                    items.append(element)
                else:
                    items = None
        digest = self.digest(start, skipped)
        return ArrayValue(elem_type, length, items, b"", digest, beyond and items is not None)


def is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _align_up(value: int, alignment: int) -> int:
    return value + (alignment - value % alignment) % alignment


def _read_header(r: _Reader, out: GGUFFile) -> None:
    if r.size < 8:
        raise r.stop("truncated", "file is too small to hold a GGUF header", 0)
    r.ensure(8)
    if bytes(memoryview(r.buf)[:4]) != MAGIC:
        raise r.stop("bad_magic", "the file does not start with the GGUF magic", 0)
    r.pos = 4
    out.version = r.u32("version")
    if struct.unpack("<I", struct.pack(">I", out.version))[0] in SUPPORTED_VERSIONS:
        out.big_endian = True
        raise r.stop("big_endian", "the file looks big-endian, which this reader does not parse", 4)
    if out.version not in SUPPORTED_VERSIONS:
        raise r.stop("unsupported_version", f"version {out.version} is not supported", 4)
    out.tensor_count = r.u64("tensor count")
    out.kv_count = r.u64("metadata count")
    limits = r.limits
    remaining = r.size - r.pos
    if out.kv_count > limits.max_metadata_entries or out.kv_count * _MIN_KV_BYTES > remaining:
        raise r.stop("absurd_count", f"metadata count {out.kv_count} cannot be right", 16)
    if out.tensor_count > limits.max_tensors or out.tensor_count * _MIN_TENSOR_BYTES > remaining:
        raise r.stop("absurd_count", f"tensor count {out.tensor_count} cannot be right", 8)


def _read_metadata(r: _Reader, out: GGUFFile) -> None:
    for _ in range(out.kv_count):
        start = r.pos
        key = r.string("metadata key")
        if key is not None and len(key.encode("utf-8")) > MAX_SPEC_KEY_BYTES:
            r.problem("oversized_key", "a metadata key is longer than 65535 bytes", start)
        vtype = r.u32("metadata value type")
        shown = key if key is not None else "<oversized key>"
        keep = r.limits.keep_token_items if key in FULL_ARRAY_KEYS else None
        value = r.value(vtype, 0, f"value of {shown!r}", keep)
        out.metadata.append(MetaEntry(key or "", vtype, value, start))


def _read_tensors(r: _Reader, out: GGUFFile) -> None:
    for _ in range(out.tensor_count):
        start = r.pos
        name = r.string("tensor name") or ""
        n_dims = r.u32("tensor dimension count")
        if n_dims > r.limits.max_dims:
            raise r.stop("absurd_count", f"tensor {name!r} claims {n_dims} dimensions", start)
        dims = tuple(r.u64("tensor dimension") for _ in range(n_dims))
        ggml_type = r.u32("tensor type")
        offset = r.u64("tensor offset")
        out.tensors.append(TensorInfo(name, dims, ggml_type, offset, start))


def _resolve_alignment(out: GGUFFile) -> None:
    for entry in out.metadata:
        if (
            entry.key == ALIGNMENT_KEY
            and entry.value_type in INTEGER_TYPES
            and isinstance(entry.value, int)
        ):
            out.declared_alignment = entry.value
            break
    declared = out.declared_alignment
    if declared is not None and is_power_of_two(declared):
        out.alignment = declared


def parse_source(
    source: ByteSource, limits: Limits | None = None, name: str | None = None
) -> GGUFFile:
    """Parse a GGUF header, metadata and tensor table, reading through a byte source.

    May raise NeedMoreData (prefix sources) or OSError (sources that fetch).
    """
    out = GGUFFile(size=source.size, path=name)
    r = _Reader(source, limits or Limits(), out)
    try:
        _read_header(r, out)
        _read_metadata(r, out)
        _read_tensors(r, out)
    except _Stop:
        _resolve_alignment(out)
        return out
    _resolve_alignment(out)
    out.info_end = r.pos
    out.data_start = _align_up(r.pos, out.alignment)
    return out


def parse_bytes(buf: Buffer, limits: Limits | None = None, path: str | None = None) -> GGUFFile:
    """Parse a GGUF header, metadata and tensor table from a bytes-like object."""
    return parse_source(BufferSource(buf), limits, path)


def parse_path(path: str | Path, limits: Limits | None = None) -> GGUFFile:
    """Memory-map a file and parse it. Raises OSError if the file cannot be read."""
    with open(path, "rb") as handle:
        if handle.seek(0, 2) == 0:
            return parse_bytes(b"", limits, str(path))
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            return parse_bytes(mapped, limits, str(path))


FIRST_CHUNK = 1 << 20
MAX_CHUNK = 16 << 20


def next_chunk(chunk: int) -> int:
    return min(chunk * 2, MAX_CHUNK)


def parse_with_fetch(
    fetch: Callable[[int, int], bytes],
    size: int,
    limits: Limits | None = None,
    name: str | None = None,
    max_bytes: int = 128 << 20,
) -> GGUFFile:
    """Drive a prefix parse with a synchronous `fetch(start, end) -> bytes` callback.

    Fetches a first chunk, parses, and on NeedMoreData fetches more and parses again, with the
    chunk doubling from 1 MiB to 16 MiB. Raises ByteCapReached before fetching past `max_bytes`.
    """
    prefix = b""
    chunk = FIRST_CHUNK
    want = min(size, chunk, max_bytes)
    while True:
        if want > len(prefix):
            data = fetch(len(prefix), want)
            if len(data) != want - len(prefix):
                raise OSError(f"fetch({len(prefix)}, {want}) returned {len(data)} bytes")
            prefix += data
        try:
            return parse_source(PrefixSource(prefix, size), limits, name)
        except NeedMoreData as more:
            if more.end_offset > max_bytes:
                raise ByteCapReached(more.end_offset, max_bytes, size) from None
            chunk = next_chunk(chunk)
            want = min(size, max_bytes, max(more.end_offset, len(prefix) + chunk))
