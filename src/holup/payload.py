"""Find out what the bytes that no tensor claims actually are.

A GGUF loader reads the header, the metadata and the tensors. Anything after the last tensor,
between tensors or in a long binary metadata value is never read, so a file can carry an
executable or an archive there without breaking. This module computes those regions, reads them
(all of a local file, a bounded head and tail of a remote one) and identifies their content with
magic numbers backed by header checks. Bytes are only ever inspected: nothing is run, nothing is
unpacked beyond a few bytes of validation, and nothing is unpickled.
"""

import base64
import binascii
import hashlib
import math
import pickletools
import re
import struct
import zlib
from collections import Counter
from collections.abc import Buffer
from dataclasses import dataclass, field
from typing import Protocol

from holup.ggml_types import tensor_nbytes
from holup.gguf import GGUFFile

try:  # optional: a Python build without bz2 still loads this module
    import bz2
except ImportError:  # pragma: no cover
    bz2 = None  # type: ignore[assignment]

EXECUTABLE = "executable"
ARCHIVE = "archive"
SCRIPT = "script"
PICKLE = "pickle"

SAMPLE = 1 << 20  # most bytes examined at each end of a region
MAX_MIN_REGION = 64  # unclaimed bytes below min(alignment, this) are treated as padding
SCRIPT_TEXT_BYTES = 4096
CANDIDATES_PER_MAGIC = 256


@dataclass(frozen=True)
class Hit:
    family: str
    name: str
    offset: int  # absolute file offset, or the offset inside a metadata value
    detail: str = ""
    base64: bool = False
    dangerous: bool = False  # a pickle that imports process or code execution functions


def _u16(data: bytes, pos: int, big: bool = False) -> int:
    return struct.unpack_from(">H" if big else "<H", data, pos)[0]


def _u32(data: bytes, pos: int, big: bool = False) -> int:
    return struct.unpack_from(">I" if big else "<I", data, pos)[0]


_PE_MACHINES = {
    0x14C: "x86",
    0x8664: "x86-64",
    0x1C0: "ARM",
    0x1C4: "ARM Thumb-2",
    0xAA64: "ARM64",
    0x200: "IA-64",
    0x5032: "RISC-V32",
    0x5064: "RISC-V64",
    0x1F0: "PowerPC",
    0xEBC: "EFI byte code",
}


def _pe(data: bytes, pos: int) -> Hit | None:
    if data[pos : pos + 2] != b"MZ" or len(data) - pos < 0x40 + 24:
        return None
    lfanew = _u32(data, pos + 0x3C)
    at = pos + lfanew
    if lfanew < 0x40 or lfanew > 1 << 20 or at + 24 > len(data) or data[at : at + 4] != b"PE\0\0":
        return None
    machine, sections = struct.unpack_from("<HH", data, at + 4)
    optional_size, flags = struct.unpack_from("<HH", data, at + 20)
    arch = _PE_MACHINES.get(machine)
    if arch is None or not 1 <= sections <= 96:
        return None
    if optional_size and not 28 <= optional_size <= 4096:
        return None
    kind = "PE DLL" if flags & 0x2000 else "PE executable"
    return Hit(EXECUTABLE, kind, pos, f"{arch}, {sections} sections")


_ELF_MACHINES = {
    3: "x86",
    8: "MIPS",
    20: "PowerPC",
    21: "PowerPC64",
    40: "ARM",
    62: "x86-64",
    183: "AArch64",
    243: "RISC-V",
    258: "LoongArch",
}


def _elf(data: bytes, pos: int) -> Hit | None:
    if data[pos : pos + 4] != b"\x7fELF" or len(data) - pos < 64:
        return None
    klass, order, version = data[pos + 4], data[pos + 5], data[pos + 6]
    if klass not in (1, 2) or order not in (1, 2) or version != 1:
        return None
    big = order == 2
    etype = _u16(data, pos + 16, big)
    machine = _u16(data, pos + 18, big)
    ehsize = _u16(data, pos + (40 if klass == 1 else 52), big)
    if etype not in (1, 2, 3, 4) or ehsize != (52 if klass == 1 else 64):
        return None
    if machine not in _ELF_MACHINES:
        return None
    bits = "32-bit" if klass == 1 else "64-bit"
    endian = "big-endian" if big else "little-endian"
    return Hit(EXECUTABLE, "ELF binary", pos, f"{bits} {endian} {_ELF_MACHINES[machine]}")


_MACHO_CPUS = {
    7: "x86",
    0x01000007: "x86-64",
    12: "ARM",
    0x0100000C: "ARM64",
    0x0200000C: "ARM64_32",
    18: "PowerPC",
    0x01000012: "PowerPC64",
}
_MACHO_MAGICS = {
    b"\xce\xfa\xed\xfe": (False, False),
    b"\xcf\xfa\xed\xfe": (False, True),
    b"\xfe\xed\xfa\xce": (True, False),
    b"\xfe\xed\xfa\xcf": (True, True),
}


def _macho(data: bytes, pos: int) -> Hit | None:
    magic = data[pos : pos + 4]
    thin = _MACHO_MAGICS.get(magic)
    if thin is not None:
        big, wide = thin
        if len(data) - pos < 28:
            return None
        cpu, _, filetype, ncmds, sizeofcmds = struct.unpack_from(
            ">IIIII" if big else "<IIIII", data, pos + 4
        )
        if cpu not in _MACHO_CPUS or not 1 <= filetype <= 12:
            return None
        if not 1 <= ncmds <= 4096 or not ncmds * 8 <= sizeofcmds <= 1 << 24:
            return None
        return Hit(
            EXECUTABLE, "Mach-O binary", pos, f"{'64' if wide else '32'}-bit {_MACHO_CPUS[cpu]}"
        )
    if magic in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        return _fat_or_class(data, pos, magic == b"\xca\xfe\xba\xbf")
    return None


def _fat_or_class(data: bytes, pos: int, fat64: bool) -> Hit | None:
    if len(data) - pos < 8:
        return None
    count = _u32(data, pos + 4, True)
    if 1 <= count <= 16:
        entry = 32 if fat64 else 20
        if len(data) - pos < 8 + entry * count:
            return None
        names = []
        for i in range(count):
            base = pos + 8 + entry * i
            cpu = _u32(data, base, True)
            offset = (
                _u32(data, base + 8, True)
                if not fat64
                else struct.unpack_from(">Q", data, base + 8)[0]
            )
            if cpu not in _MACHO_CPUS or offset < 8 + entry * count:
                return None
            names.append(_MACHO_CPUS[cpu])
        return Hit(EXECUTABLE, "Mach-O universal binary", pos, ", ".join(names))
    major = _u16(data, pos + 6, True)
    is_class = not fat64 and 45 <= major <= 90 and _u16(data, pos + 4, True) <= 10
    if is_class and len(data) - pos >= 10 and _u16(data, pos + 8, True) >= 1:
        return Hit(EXECUTABLE, "Java class file", pos, f"major version {major}")
    return None


_ZIP_METHODS = frozenset({0, 8, 9, 12, 14, 93, 95, 98})
_RUNNABLE_NAME = re.compile(r"(?i)\.(?:exe|dll|so|dylib|sh|bat|cmd|ps1|py|jar|class|scr|msi)$")


def _zip(data: bytes, pos: int) -> Hit | None:
    if data[pos : pos + 4] != b"PK\x03\x04" or len(data) - pos < 31:
        return None
    version, _, method = struct.unpack_from("<HHH", data, pos + 4)
    name_len = _u16(data, pos + 26)
    if version > 63 or method not in _ZIP_METHODS or not 1 <= name_len <= 1024:
        return None
    raw = data[pos + 30 : pos + 30 + name_len]
    if len(raw) != name_len or any(b < 0x20 or b == 0x7F for b in raw):
        return None
    name = raw.decode("utf-8", "replace")
    if name.startswith("META-INF/") or name.endswith(".class"):
        label = "JAR archive"
    else:
        label = "ZIP archive"
    note = "first entry " + repr(name[:60])
    if _RUNNABLE_NAME.search(name):
        note += " (looks runnable)"
    return Hit(ARCHIVE, label, pos, note)


def _inflates(chunk: bytes, wbits: int, need: int) -> bool:
    """True when `chunk` starts a valid deflate stream that yields at least `need` bytes."""
    try:
        out = zlib.decompressobj(wbits).decompress(chunk, 1 << 16)
    except zlib.error:
        return False
    return len(out) >= need


def _gzip(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 10]
    if len(head) < 10 or head[:3] != b"\x1f\x8b\x08" or head[3] & 0xE0:
        return None
    if head[8] not in (0, 2, 4) or not (head[9] <= 13 or head[9] == 255):
        return None
    if not _inflates(data[pos : pos + 4096], 31, 1):
        return None
    return Hit(ARCHIVE, "gzip stream", pos)


def _zlib(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 2]
    if len(head) < 2 or head[0] & 0x0F != 8 or head[0] >> 4 > 7 or head[1] & 0x20:
        return None
    if (head[0] * 256 + head[1]) % 31:
        return None
    if not _inflates(data[pos : pos + 4096], 15, 16):
        return None
    return Hit(ARCHIVE, "zlib stream", pos)


def _bzip2(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 10]
    if len(head) < 10 or head[:3] != b"BZh" or not 0x31 <= head[3] <= 0x39:
        return None
    if head[4:10] not in (b"\x31\x41\x59\x26\x53\x59", b"\x17\x72\x45\x38\x50\x90"):
        return None
    if bz2 is not None:
        try:
            bz2.BZ2Decompressor().decompress(data[pos : pos + 4096], 64)
        except (OSError, ValueError, EOFError):
            return None
    return Hit(ARCHIVE, "bzip2 stream", pos)


def _xz(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 12]
    if len(head) < 12 or head[:6] != b"\xfd7zXZ\x00":
        return None
    if head[6] != 0 or head[7] & 0xF0 or zlib.crc32(head[6:8]) != _u32(head, 8):
        return None
    return Hit(ARCHIVE, "xz stream", pos)


def _sevenzip(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 32]
    if len(head) < 32 or head[:6] != b"7z\xbc\xaf\x27\x1c" or head[6] != 0 or head[7] > 5:
        return None
    if zlib.crc32(head[12:32]) != _u32(head, 8):
        return None
    return Hit(ARCHIVE, "7-Zip archive", pos)


def _rar(data: bytes, pos: int) -> Hit | None:
    if data[pos : pos + 7] == b"Rar!\x1a\x07\x00":
        return Hit(ARCHIVE, "RAR archive", pos, "version 4")
    if data[pos : pos + 8] == b"Rar!\x1a\x07\x01\x00":
        return Hit(ARCHIVE, "RAR archive", pos, "version 5")
    return None


def _tar(data: bytes, pos: int) -> Hit | None:
    block = data[pos : pos + 512]
    if len(block) < 512 or block[257:262] != b"ustar":
        return None
    field_ = block[148:156].rstrip(b"\0 ").lstrip(b" ")
    if not field_ or any(c not in b"01234567" for c in field_):
        return None
    total = sum(block[:148]) + 8 * 32 + sum(block[156:])
    if total != int(field_, 8):
        return None
    name = block[:100].split(b"\0", 1)[0].decode("utf-8", "replace")
    return Hit(ARCHIVE, "tar archive", pos, "first entry " + repr(name[:60]))


_DANGEROUS_MODULES = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "builtins",
        "__builtin__",
        "sys",
        "socket",
        "shutil",
        "runpy",
        "pty",
        "ctypes",
        "importlib",
        "webbrowser",
        "commands",
        "pickle",
    }
)
_DANGEROUS_NAMES = frozenset({"eval", "exec", "system", "popen", "__import__", "compile"})
_PROTO0 = re.compile(rb"c[A-Za-z_][\w.]*\n[A-Za-z_][\w.]*\n")
_PICKLE_FIRST = frozenset(b"c}])(KMXqNTFIJVSU\x95\x8c\x8a")


def _pickle(data: bytes, pos: int) -> Hit | None:
    head = data[pos : pos + 2]
    if len(head) < 2:
        return None
    if head[0] == 0x80:
        if not 2 <= head[1] <= 5 or pos + 2 >= len(data) or data[pos + 2] not in _PICKLE_FIRST:
            return None
    elif not _PROTO0.match(data, pos):
        return None
    ops = 0
    strings: list[str] = []
    imports: list[str] = []
    try:
        for opcode, arg, _ in pickletools.genops(data[pos : pos + 65536]):
            ops += 1
            if opcode.name == "GLOBAL" and isinstance(arg, str):
                imports.append(arg.replace(" ", "."))
            elif opcode.name == "STACK_GLOBAL" and len(strings) >= 2:
                imports.append(f"{strings[-2]}.{strings[-1]}")
            elif isinstance(arg, str):
                strings.append(arg[:80])
            if opcode.name == "STOP":
                break
    except (ValueError, TypeError, struct.error) as exc:
        if not any(word in str(exc) for word in ("exhausted", "remain", "expected")):
            return None
    if ops < 4:
        return None
    dangerous = [
        i
        for i in imports
        if i.split(".", 1)[0] in _DANGEROUS_MODULES or i.rsplit(".", 1)[-1] in _DANGEROUS_NAMES
    ]
    detail = f"{ops} opcodes"
    if dangerous:
        detail += ", imports " + ", ".join(sorted(set(dangerous))[:4])
    return Hit(PICKLE, "Python pickle", pos, detail, dangerous=bool(dangerous))


_SHEBANG = re.compile(rb"#![ \t]*(/usr/bin/env[ \t]+(?:-\S+[ \t]+)?[\w.+-]+|/[\w./+-]+)")
_INTERPRETER = (
    (re.compile(r"(?:^|/|\s)(?:ba|z|da|a|k)?sh$"), "shell"),
    (re.compile(r"python[\d.]*$"), "Python"),
    (re.compile(r"(?:pwsh|powershell)$"), "PowerShell"),
    (re.compile(r"perl[\d.]*$"), "Perl"),
    (re.compile(r"ruby[\d.]*$"), "Ruby"),
    (re.compile(r"(?:node|nodejs|deno|bun)$"), "JavaScript"),
    (re.compile(r"php[\d.]*$"), "PHP"),
)
_MARKERS: dict[str, tuple[re.Pattern[str], ...]] = {
    "shell": tuple(
        re.compile(p)
        for p in (
            r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z)?sh\b",
            r"\bchmod\s+(?:-\w+\s+)?(?:\+[rwx]*x|[0-7]*[1357]\d\d)\b",
            r"\bbase64\s+(?:-d|--decode)\b",
            r"/dev/tcp/",
            r"\bnohup\b",
            r"\beval\s+[\"'$(`]",
            r"\bnc\s+(?:-\w+\s+)*-\w*e\b",
            r"\b(?:rm\s+-rf|mkfifo)\s",
        )
    ),
    "Python": tuple(
        re.compile(p)
        for p in (
            r"\bimport\s+(?:os|subprocess|socket|ctypes|pty)\b",
            r"\bos\.(?:system|popen|exec\w*)\(",
            r"\bsubprocess\.(?:Popen|run|call|check_output)\(",
            r"\bexec\(",
            r"\beval\(",
            r"__import__\(",
            r"\bbase64\.b64decode\(",
            r"\bmarshal\.loads\(",
            r"\burllib\.request\b|\brequests\.(?:get|post)\(",
        )
    ),
    "PowerShell": tuple(
        re.compile(p, re.IGNORECASE)
        for p in (
            r"\s-(?:enc|encodedcommand)\b",
            r"\binvoke-expression\b|\biex\b[ (]",
            r"net\.webclient",
            r"downloadstring|downloadfile",
            r"frombase64string",
            r"\bstart-process\b",
            r"-executionpolicy\s+bypass",
            r"-windowstyle\s+hidden",
        )
    ),
}


def _texty(raw: bytes) -> bool:
    if not raw or b"\0" in raw:
        return False
    ok = sum(1 for b in raw if 0x20 <= b < 0x7F or b in b"\t\n\r") + sum(
        1 for b in raw if b >= 0x80
    )
    return ok >= 0.97 * len(raw)


def _script(data: bytes, pos: int, markers_needed: int) -> Hit | None:
    raw = data[pos : pos + SCRIPT_TEXT_BYTES]
    if not _texty(raw):
        return None
    shebang = _SHEBANG.match(raw)
    if shebang:
        interpreter = shebang.group(1).decode("ascii", "replace")
        for pattern, language in _INTERPRETER:
            if pattern.search(interpreter):
                return Hit(SCRIPT, f"{language} script", pos, f"starts with #!{interpreter[:60]}")
        return Hit(SCRIPT, "script", pos, f"starts with #!{interpreter[:60]}")
    text = raw.decode("utf-8", "replace")
    best: tuple[int, str] = (0, "")
    for language, patterns in _MARKERS.items():
        count = sum(1 for p in patterns if p.search(text))
        if count > best[0]:
            best = (count, language)
    if best[0] >= markers_needed:
        return Hit(SCRIPT, f"{best[1]} script", pos, f"{best[0]} execution or download idioms")
    return None


_B64_CHARS = re.compile(rb"[A-Za-z0-9+/_-]+={0,2}")
_BINARY = (_pe, _elf, _macho, _zip, _gzip, _bzip2, _xz, _sevenzip, _rar, _tar)


def _base64(data: bytes, pos: int, markers_needed: int) -> Hit | None:
    raw = b"".join(data[pos : pos + 16384].split())
    if len(raw) < 128 or not _B64_CHARS.fullmatch(raw):
        return None
    raw = raw[: len(raw) // 4 * 4][:8192]
    try:
        decoded = base64.b64decode(raw.replace(b"-", b"+").replace(b"_", b"/"))
    except (binascii.Error, ValueError):
        return None
    inner = _at_start(decoded, 0, markers_needed, allow_base64=False)
    if inner is None:
        return None
    return Hit(inner.family, inner.name, pos, inner.detail, True, inner.dangerous)


def _at_start(data: bytes, pos: int, markers_needed: int, allow_base64: bool = True) -> Hit | None:
    for check in (*_BINARY, _zlib):
        hit = check(data, pos)
        if hit:
            return hit
    hit = _pickle(data, pos) or _script(data, pos, markers_needed)
    if hit:
        return hit
    return _base64(data, pos, markers_needed) if allow_base64 else None


_EMBEDDED: tuple[tuple[bytes, int, object], ...] = (
    (b"MZ", 0, _pe),
    (b"\x7fELF", 0, _elf),
    (b"\xcf\xfa\xed\xfe", 0, _macho),
    (b"\xce\xfa\xed\xfe", 0, _macho),
    (b"\xfe\xed\xfa\xcf", 0, _macho),
    (b"\xfe\xed\xfa\xce", 0, _macho),
    (b"\xca\xfe\xba\xbe", 0, _macho),
    (b"\xca\xfe\xba\xbf", 0, _macho),
    (b"PK\x03\x04", 0, _zip),
    (b"\x1f\x8b\x08", 0, _gzip),
    (b"BZh", 0, _bzip2),
    (b"\xfd7zXZ\x00", 0, _xz),
    (b"7z\xbc\xaf\x27\x1c", 0, _sevenzip),
    (b"Rar!\x1a\x07", 0, _rar),
    (b"ustar", 257, _tar),
)


def identify(
    data: bytes, base: int = 0, *, embedded: bool = True, markers_needed: int = 2
) -> list[Hit]:
    """Identify what `data` holds. Offsets in the hits are `base` plus the offset in `data`.

    The content is expected to start at the first non-zero byte. With `embedded`, strong
    signatures are also looked for at any later offset.
    """
    first = len(data) - len(data.lstrip(b"\0"))
    hits: dict[int, Hit] = {}
    if first < len(data):
        start = _at_start(data, first, markers_needed)
        if start:
            hits[first] = start
    if embedded:
        for magic, back, check in _EMBEDDED:
            found = 0
            at = data.find(magic)
            while at != -1 and found < CANDIDATES_PER_MAGIC:
                pos = at - back
                if pos >= 0 and pos not in hits:
                    hit = check(data, pos)  # type: ignore[operator]
                    if hit:
                        hits[pos] = hit
                found += 1
                at = data.find(magic, at + 1)
    return [
        Hit(h.family, h.name, base + pos, h.detail, h.base64, h.dangerous)
        for pos, h in sorted(hits.items())
    ]


def entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte."""
    if not data:
        return 0.0
    total = len(data)
    return -sum(n / total * math.log2(n / total) for n in Counter(data).values())


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    kind: str  # "tail", "gap", "before-data" or "header-padding"

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def describe(self) -> str:
        return {
            "tail": "after the last tensor",
            "gap": "between tensors",
            "before-data": "before the first tensor",
            "header-padding": "between the tensor table and the data",
        }[self.kind]


def min_region(gguf: GGUFFile) -> int:
    return max(1, min(gguf.alignment, MAX_MIN_REGION))


def unclaimed_regions(gguf: GGUFFile) -> list[Region]:
    """The byte ranges no tensor claims, past the padding that alignment explains.

    Empty when the tensor table is incomplete or some tensor has no computable size, because
    the claimed ranges are then unknown.
    """
    if not gguf.complete or gguf.data_start is None or gguf.info_end is None:
        return []
    data_start = gguf.data_start
    if data_start > gguf.size:
        return []
    extents: list[tuple[int, int]] = []
    for t in gguf.tensors:
        if gguf.format == "safetensors":
            extents.append((data_start + t.offset, data_start + (t.end or 0)))
            continue
        nbytes = tensor_nbytes(t.ggml_type, t.dims)
        if nbytes is None:
            return []
        extents.append((data_start + t.offset, data_start + t.offset + nbytes))
    merged: list[list[int]] = []
    for start, end in sorted(extents):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out: list[Region] = []
    cursor = data_start
    least = min_region(gguf)

    def add(start: int, end: int, kind: str) -> None:
        end = min(end, gguf.size)
        if end - start >= least:
            out.append(Region(start, end, kind))

    add(gguf.info_end, data_start, "header-padding")
    for index, (start, end) in enumerate(merged):
        add(cursor, start, "before-data" if index == 0 else "gap")
        cursor = max(cursor, end)
    add(cursor, gguf.size, "tail")
    return out


class RangeReader(Protocol):
    def read_range(self, start: int, end: int) -> bytes: ...


class BufferRanges:
    """Exact byte ranges out of a buffer already in hand: a memory map, or bytes."""

    def __init__(self, buf: Buffer) -> None:
        self.buf = buf

    def read_range(self, start: int, end: int) -> bytes:
        return bytes(memoryview(self.buf)[start:end])


@dataclass
class Sample:
    region: Region
    head: bytes = b""
    head_start: int = 0
    tail: bytes = b""
    tail_start: int = 0
    sha256: str | None = None  # of the whole region, when all of it was read
    nonzero: bool = False
    read: int = 0
    complete: bool = False


_CHUNK = 1 << 20


def sample_all(reader: RangeReader, region: Region) -> Sample:
    """Read a whole region in chunks, hashing it and keeping its head and tail for inspection."""
    sample = Sample(region, complete=True, head_start=region.start)
    digest = hashlib.sha256()
    pos = region.start
    head = bytearray()
    first: int | None = None
    while pos < region.end:
        chunk = reader.read_range(pos, min(pos + _CHUNK, region.end))
        if not chunk:
            raise OSError("the byte source returned no data")
        digest.update(chunk)
        sample.read += len(chunk)
        if first is None and chunk.count(0) != len(chunk):
            sample.nonzero = True
            skip = len(chunk) - len(chunk.lstrip(b"\0"))
            first = pos + skip
            sample.head_start = first
            head += chunk[skip:]
        elif first is not None and len(head) < SAMPLE:
            head += chunk
        pos += len(chunk)
    sample.sha256 = digest.hexdigest()
    if first is None:
        return sample
    sample.head = bytes(head[:SAMPLE])
    tail_from = max(first + SAMPLE, region.end - SAMPLE)
    if tail_from < region.end:
        sample.tail_start = tail_from
        sample.tail = reader.read_range(tail_from, region.end)
    return sample


def sample_budget(reader: RangeReader, region: Region, allot: int) -> Sample:
    """Read at most `allot` bytes of a region: all of it, or the start and the end."""
    if allot >= region.length:
        return sample_all(reader, region)
    head_n = allot // 2
    sample = Sample(region, head_start=region.start, tail_start=region.end - (allot - head_n))
    sample.head = reader.read_range(region.start, region.start + head_n)
    sample.tail = reader.read_range(sample.tail_start, region.end)
    sample.read = len(sample.head) + len(sample.tail)
    sample.nonzero = bool(sample.head.strip(b"\0")) or bool(sample.tail.strip(b"\0"))
    first = len(sample.head) - len(sample.head.lstrip(b"\0"))
    if first < len(sample.head):
        sample.head, sample.head_start = sample.head[first:], region.start + first
    return sample


@dataclass
class RegionReport:
    region: Region
    sha256: str | None
    entropy: float | None
    nonzero: bool
    complete: bool
    read: int
    hits: list[Hit] = field(default_factory=list)

    @property
    def first_content(self) -> int:
        return self.hits[0].offset if self.hits else self.region.start


HIGH_ENTROPY = 7.5
HIGH_ENTROPY_MIN_BYTES = 4096


def analyze_sample(sample: Sample, markers_needed: int = 2) -> RegionReport:
    region = sample.region
    if not sample.nonzero:
        return RegionReport(region, sample.sha256, None, False, sample.complete, sample.read)
    hits = identify(sample.head, sample.head_start, markers_needed=markers_needed)
    if sample.tail:
        seen = {h.offset for h in hits}
        hits += [
            h
            for h in identify(sample.tail, sample.tail_start, embedded=True, markers_needed=99)
            if h.offset not in seen
        ]
    hits.sort(key=lambda h: h.offset)
    measured = (
        sample.head if len(sample.head) >= HIGH_ENTROPY_MIN_BYTES else sample.head + sample.tail
    )
    return RegionReport(
        region,
        sample.sha256,
        entropy(measured),
        True,
        sample.complete,
        sample.read,
        hits,
    )


def is_unexplained_blob(report: RegionReport) -> bool:
    return (
        report.nonzero
        and not report.hits
        and report.region.length >= HIGH_ENTROPY_MIN_BYTES
        and report.entropy is not None
        and report.entropy >= HIGH_ENTROPY
    )
