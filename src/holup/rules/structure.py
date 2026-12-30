"""Rules about the shape of the file: header, tables, offsets and sizes."""

from collections import Counter

from holup.findings import Finding, Rule, Severity
from holup.ggml_types import GGML_TYPES, tensor_nbytes
from holup.gguf import ALIGNMENT_KEY, GGUFFile, is_power_of_two

CAT = "structure"
MAX_TENSOR_NAME_BYTES = 64
MAX_DIM_PRODUCT = 2**63 - 1


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


BAD_MAGIC = _r(
    "HU001",
    "File does not start with the GGUF magic",
    Severity.HIGH,
    "A GGUF file begins with the four bytes GGUF. Anything else is a different format or a "
    "damaged file, and a loader that guesses may misparse it.",
)
BAD_VERSION = _r(
    "HU002",
    "Unsupported GGUF version",
    Severity.MEDIUM,
    "Only versions 2 and 3 are parsed. Version 1 used narrower counts and unknown versions have "
    "no defined layout, so nothing after the version field can be trusted.",
)
BIG_ENDIAN = _r(
    "HU003",
    "File appears to be big-endian",
    Severity.LOW,
    "The version field only makes sense when its bytes are swapped. Big-endian files are legal "
    "in version 3 but rare, and this tool does not parse them, so the rest was not checked.",
)
ABSURD_COUNT = _r(
    "HU004",
    "Implausible count in the file",
    Severity.HIGH,
    "A metadata, tensor, array or dimension count is larger than the configured limit or larger "
    "than the file could possibly hold. Loaders that preallocate from counts can be driven out "
    "of memory this way.",
)
TRUNCATED = _r(
    "HU005",
    "File ends inside the header or tables",
    Severity.HIGH,
    "A field runs past the end of the file, so the header, metadata or tensor table is cut off.",
)
STRING_PAST_END = _r(
    "HU006",
    "String length reaches past the end of the file",
    Severity.HIGH,
    "A length-prefixed string claims more bytes than remain in the file. This is a classic "
    "out-of-bounds read trigger in naive parsers.",
)
INVALID_UTF8 = _r(
    "HU007",
    "String is not valid UTF-8",
    Severity.MEDIUM,
    "GGUF strings are UTF-8. Invalid bytes in keys or values can confuse downstream tools that "
    "decode them differently from each other.",
)
DUPLICATE_KEY = _r(
    "HU008",
    "Duplicate metadata key",
    Severity.MEDIUM,
    "The same key appears more than once. Different loaders keep the first or the last value, "
    "so a file can show one thing to a reviewer and another to the runtime.",
)
UNKNOWN_TYPE = _r(
    "HU009",
    "Unknown metadata value type",
    Severity.HIGH,
    "The value type id is not defined by the specification, so the size of the value is "
    "unknown and parsing cannot continue.",
)
DEEP_ARRAY = _r(
    "HU010",
    "Arrays nested too deeply",
    Severity.HIGH,
    "Arrays can contain arrays. Extreme nesting is not used by real models and can exhaust the "
    "stack of a recursive parser.",
)
DIM_OVERFLOW = _r(
    "HU011",
    "Tensor dimensions overflow",
    Severity.HIGH,
    "The product of the dimensions does not fit in a signed 64-bit integer. Size arithmetic "
    "that wraps can make a loader allocate a small buffer and then write a large tensor into it.",
)
MISALIGNED = _r(
    "HU012",
    "Tensor offset is not aligned",
    Severity.MEDIUM,
    "Tensor offsets must be multiples of the file alignment. Misaligned tensors break mapped "
    "access and usually indicate a hand-edited or corrupt file.",
)
OUT_OF_BOUNDS = _r(
    "HU013",
    "Tensor data lies outside the file",
    Severity.HIGH,
    "A tensor's offset and size reach past the end of the file. A loader that trusts them "
    "reads or maps memory it does not own.",
)
OVERLAP = _r(
    "HU014",
    "Tensors overlap",
    Severity.HIGH,
    "Two tensors claim some of the same bytes. Real converters never do this, and it lets one "
    "tensor's contents be rewritten by editing another.",
)
SIZE_MISMATCH = _r(
    "HU015",
    "Tensor type and shape are inconsistent",
    Severity.MEDIUM,
    "The tensor type is unknown, or the first dimension is not a multiple of the type's block "
    "size, so the tensor has no well-defined byte size.",
)
UNACCOUNTED = _r(
    "HU016",
    "Bytes in the file belong to no tensor",
    Severity.MEDIUM,
    "More bytes sit before, between or after the tensors than alignment padding explains. Extra "
    "data can be appended to a model file without breaking it, which makes it a place to hide "
    "payloads. When the payload rules (HU701 to HU705) identify what the bytes are, their "
    "finding replaces this one for that region, so one problem is reported once.",
)
BAD_ALIGNMENT = _r(
    "HU017",
    "Invalid general.alignment",
    Severity.MEDIUM,
    "The alignment must be a power of two, and the specification asks for a multiple of 8. "
    "Loaders disagree on how to handle anything else.",
)
OVERSIZED = _r(
    "HU018",
    "Name or string larger than allowed",
    Severity.LOW,
    "A metadata key is longer than 65535 bytes, a tensor name is longer than 64 bytes, or a "
    "string exceeds the configured size limit and was skipped.",
)

RULES = (
    BAD_MAGIC,
    BAD_VERSION,
    BIG_ENDIAN,
    ABSURD_COUNT,
    TRUNCATED,
    STRING_PAST_END,
    INVALID_UTF8,
    DUPLICATE_KEY,
    UNKNOWN_TYPE,
    DEEP_ARRAY,
    DIM_OVERFLOW,
    MISALIGNED,
    OUT_OF_BOUNDS,
    OVERLAP,
    SIZE_MISMATCH,
    UNACCOUNTED,
    BAD_ALIGNMENT,
    OVERSIZED,
)

_PROBLEM_RULES = {
    "bad_magic": BAD_MAGIC,
    "unsupported_version": BAD_VERSION,
    "big_endian": BIG_ENDIAN,
    "absurd_count": ABSURD_COUNT,
    "truncated": TRUNCATED,
    "string_past_end": STRING_PAST_END,
    "invalid_utf8": INVALID_UTF8,
    "unknown_type": UNKNOWN_TYPE,
    "deep_array": DEEP_ARRAY,
    "oversized_key": OVERSIZED,
    "oversized_string": OVERSIZED,
}


def check(gguf: GGUFFile) -> list[Finding]:
    findings = [_PROBLEM_RULES[p.kind].finding(p.message, offset=p.offset) for p in gguf.problems]
    findings += _duplicate_keys(gguf)
    findings += _alignment(gguf)
    if gguf.complete:
        findings += _tensors(gguf)
    return findings


def _duplicate_keys(gguf: GGUFFile) -> list[Finding]:
    counts = Counter(entry.key for entry in gguf.metadata)
    return [
        DUPLICATE_KEY.finding(f"key appears {n} times", location=f"metadata {key!r}")
        for key, n in counts.items()
        if n > 1
    ]


def _alignment(gguf: GGUFFile) -> list[Finding]:
    value = gguf.declared_alignment
    if value is None:
        return []
    where = f"metadata {ALIGNMENT_KEY!r}"
    if not is_power_of_two(value):
        return [BAD_ALIGNMENT.finding(f"{value} is not a power of two", location=where)]
    if value % 8:
        msg = f"{value} is not a multiple of 8 as the specification requires"
        return [BAD_ALIGNMENT.finding(msg, location=where, severity=Severity.LOW)]
    return []


def _tensors(gguf: GGUFFile) -> list[Finding]:
    findings: list[Finding] = []
    data_start = gguf.data_start or 0
    available = gguf.size - data_start
    out_of_bounds = False
    extents: list[tuple[int, int, str]] = []  # start, end relative to tensor data, name
    unsized: list[int] = []  # offsets of tensors whose size is unknown (HU015 reports them)
    for t in gguf.tensors:
        where = f"tensor {t.name!r}"
        if len(t.name.encode("utf-8")) > MAX_TENSOR_NAME_BYTES:
            findings.append(OVERSIZED.finding("tensor name is over 64 bytes", where, t.info_offset))
        elements = 1
        for dim in t.dims:
            elements *= dim
        if elements > MAX_DIM_PRODUCT or any(dim > MAX_DIM_PRODUCT for dim in t.dims):
            findings.append(DIM_OVERFLOW.finding(f"dims {t.dims} overflow int64", where))
            continue
        info = GGML_TYPES.get(t.ggml_type)
        if info is None:
            findings.append(SIZE_MISMATCH.finding(f"unknown tensor type {t.ggml_type}", where))
        elif info.block_size and t.dims and t.dims[0] % info.block_size:
            msg = f"first dimension {t.dims[0]} is not a multiple of {info.name} block size"
            findings.append(SIZE_MISMATCH.finding(msg, where))
        if t.offset % gguf.alignment:
            msg = f"offset {t.offset} is not a multiple of {gguf.alignment}"
            findings.append(MISALIGNED.finding(msg, where, t.info_offset))
        nbytes = tensor_nbytes(t.ggml_type, t.dims)
        if nbytes is None:
            unsized.append(t.offset)
            if t.offset > available:
                out_of_bounds = True
                findings.append(OUT_OF_BOUNDS.finding("offset is past the end of the file", where))
            continue
        if t.offset + nbytes > available:
            out_of_bounds = True
            msg = f"bytes {t.offset}..{t.offset + nbytes} exceed the {max(available, 0)} available"
            findings.append(OUT_OF_BOUNDS.finding(msg, where))
        extents.append((t.offset, t.offset + nbytes, t.name))
    findings += _overlaps_and_gaps(
        gguf,
        extents,
        unsized,
        check_gaps=not out_of_bounds,
        fully_sized=len(extents) == len(gguf.tensors),
    )
    return findings


def _overlaps_and_gaps(
    gguf: GGUFFile,
    extents: list[tuple[int, int, str]],
    unsized: list[int],
    check_gaps: bool,
    fully_sized: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    ordered = sorted(extents)
    for (a_start, a_end, a_name), (b_start, _, b_name) in zip(ordered, ordered[1:], strict=False):
        if a_end > b_start and a_start != a_end:
            msg = f"{a_name!r} (ends at {a_end}) overlaps {b_name!r} (starts at {b_start})"
            findings.append(OVERLAP.finding(msg))
        elif check_gaps and b_start - a_end >= gguf.alignment:
            if any(a_end <= offset <= b_start for offset in unsized):
                continue  # the gap is a tensor of unknown size, not hidden bytes
            msg = f"{b_start - a_end} unaccounted bytes between {a_name!r} and {b_name!r}"
            findings.append(UNACCOUNTED.finding(msg, offset=(gguf.data_start or 0) + a_end))
    if not (check_gaps and fully_sized):
        return findings
    data_start = gguf.data_start or 0
    if ordered and ordered[0][0] >= gguf.alignment:
        msg = f"{ordered[0][0]} unaccounted bytes before the first tensor"
        findings.append(UNACCOUNTED.finding(msg, offset=data_start))
    end = data_start + max((e[1] for e in ordered), default=0)
    if gguf.size - end >= gguf.alignment:
        msg = f"{gguf.size - end} bytes follow the last tensor"
        findings.append(UNACCOUNTED.finding(msg, offset=end))
    return findings
