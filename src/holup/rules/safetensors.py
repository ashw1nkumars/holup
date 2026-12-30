"""Rules for safetensors files: the header, the tensor table and the byte spans. The metadata
rules (HU2xx) cover `__metadata__`, and the payload rules (HU701 to HU706) cover unclaimed bytes."""

from holup.findings import Finding, Rule, Severity
from holup.gguf import GGUFFile
from holup.safetensors import DTYPE_BITS, DUPLICATE, JSON_BAD, LENGTH, MAX_USIZE

CAT = "structure"


def _r(rule_id: str, title: str, severity: Severity, rationale: str) -> Rule:
    return Rule(rule_id, title, severity, CAT, rationale)


HEADER_LENGTH = _r(
    "HU021",
    "safetensors header length is implausible",
    Severity.HIGH,
    "A safetensors file starts with an 8-byte header length. The file is shorter than eight "
    "bytes, the length is over the 100 MB limit the reference implementation enforces, or it "
    "reaches past the end of the file. A reader that trusts it allocates or reads memory it "
    "does not own.",
)
BAD_HEADER = _r(
    "HU022",
    "safetensors header is not valid JSON of the expected shape",
    Severity.HIGH,
    "The header is not UTF-8, not JSON, not an object, `__metadata__` is not an object of "
    "strings, or a tensor entry lacks a dtype string, a shape list of non-negative integers or "
    "two data_offsets. Different parsers recover differently from a broken header, so the rest "
    "was not checked.",
)
DUPLICATE_HEADER_KEY = _r(
    "HU023",
    "Duplicate key in the safetensors header",
    Severity.MEDIUM,
    "The same key appears twice in one JSON object, for a tensor name, a metadata key or a "
    "tensor field. JSON parsers keep the first or the last value, so a file can show one "
    "tensor to a reviewer and another to a loader. The reference implementation rejects it.",
)
UNKNOWN_DTYPE = _r(
    "HU024",
    "Unknown safetensors dtype",
    Severity.MEDIUM,
    "The dtype is not one the format defines, so the size of a tensor element is unknown and "
    "the byte span cannot be checked.",
)
SIZE_MISMATCH = _r(
    "HU025",
    "Tensor shape and dtype do not match the byte span",
    Severity.MEDIUM,
    "The shape times the dtype size is not the number of bytes between the tensor's two "
    "data_offsets, the size overflows 64 bits, or a sub-byte dtype does not fill whole bytes. "
    "The reference implementation rejects such a file.",
)
OFFSET_RANGE = _r(
    "HU026",
    "Tensor offsets are out of range",
    Severity.HIGH,
    "A tensor's data_offsets end before they start or reach past the end of the file. A loader "
    "that trusts them reads or maps memory it does not own.",
)
OVERLAP = _r(
    "HU027",
    "safetensors tensors overlap",
    Severity.HIGH,
    "Two tensors claim some of the same bytes. Real writers never do this, and it lets one "
    "tensor's contents be rewritten by editing another.",
)
GAP = _r(
    "HU028",
    "Bytes between safetensors tensors belong to no tensor",
    Severity.MEDIUM,
    "The tensor spans must be contiguous and start at zero. Bytes before the first tensor or "
    "between two tensors are read by no loader, which makes them a place to hide payloads. "
    "When the payload rules (HU701 to HU705) identify what the bytes are, their finding "
    "replaces this one for that region.",
)
TRAILING = _r(
    "HU029",
    "Bytes follow the last safetensors tensor",
    Severity.MEDIUM,
    "The reference implementation rejects a file whose last tensor ends before the end of the "
    "file. Extra bytes can be appended without breaking the file, which makes them a place to "
    "hide payloads. When the payload rules (HU701 to HU705) identify what the bytes are, their "
    "finding replaces this one.",
)

RULES = (
    HEADER_LENGTH,
    BAD_HEADER,
    DUPLICATE_HEADER_KEY,
    UNKNOWN_DTYPE,
    SIZE_MISMATCH,
    OFFSET_RANGE,
    OVERLAP,
    GAP,
    TRAILING,
)
_PROBLEM_RULES = {LENGTH: HEADER_LENGTH, JSON_BAD: BAD_HEADER, DUPLICATE: DUPLICATE_HEADER_KEY}


def check(gguf: GGUFFile) -> list[Finding]:
    findings = [_PROBLEM_RULES[p.kind].finding(p.message, offset=p.offset) for p in gguf.problems]
    if gguf.complete:
        findings += _tensors(gguf)
    return findings


def _span_bytes(dtype: str, dims: tuple[int, ...]) -> tuple[int | None, str]:
    """The bytes a tensor needs, or None and why not."""
    count = 1
    for dim in dims:
        if dim == 0:
            return 0, ""
        count *= dim
    bits = count * DTYPE_BITS[dtype]
    if count > MAX_USIZE or bits > MAX_USIZE:
        return None, f"shape {list(dims)} of {dtype} overflows 64 bits"
    if bits % 8:
        return None, f"shape {list(dims)} of {dtype} is not a whole number of bytes"
    return bits // 8, ""


def _tensors(gguf: GGUFFile) -> list[Finding]:
    findings: list[Finding] = []
    data_start = gguf.data_start or 0
    available = gguf.size - data_start
    out_of_range = False
    extents: list[tuple[int, int, str]] = []
    for t in gguf.tensors:
        where = f"tensor {t.name!r}"
        start, end = t.offset, t.end if t.end is not None else t.offset
        if t.dtype not in DTYPE_BITS:
            findings.append(UNKNOWN_DTYPE.finding(f"unknown dtype {t.dtype!r}", where))
        else:
            nbytes, why = _span_bytes(t.dtype, t.dims)
            if nbytes is None:
                findings.append(SIZE_MISMATCH.finding(why, where))
            elif end >= start and end - start != nbytes:
                msg = (
                    f"shape {list(t.dims)} of {t.dtype} needs {nbytes} bytes, "
                    f"but the offsets span {end - start}"
                )
                findings.append(SIZE_MISMATCH.finding(msg, where))
        if end < start:
            out_of_range = True
            findings.append(
                OFFSET_RANGE.finding(f"offsets {start}..{end} end before they start", where)
            )
            continue
        if end > available:
            out_of_range = True
            msg = f"bytes {start}..{end} exceed the {max(available, 0)} available"
            findings.append(OFFSET_RANGE.finding(msg, where))
        extents.append((start, end, t.name))
    findings += _overlaps_and_gaps(gguf, sorted(extents), check_gaps=not out_of_range)
    return findings


def _overlaps_and_gaps(
    gguf: GGUFFile, ordered: list[tuple[int, int, str]], check_gaps: bool
) -> list[Finding]:
    findings: list[Finding] = []
    data_start = gguf.data_start or 0
    cursor, last = 0, None  # furthest end so far, and the tensor that reaches it
    for start, end, name in ordered:
        if start == end:
            continue
        if start < cursor:
            msg = f"{last!r} (ends at {cursor}) overlaps {name!r} (starts at {start})"
            findings.append(OVERLAP.finding(msg))
        elif start > cursor and check_gaps:
            if last is None:
                msg = f"{start} unaccounted bytes before the first tensor"
            else:
                msg = f"{start - cursor} unaccounted bytes between {last!r} and {name!r}"
            findings.append(GAP.finding(msg, offset=data_start + cursor))
        if end > cursor:
            cursor, last = end, name
    if check_gaps and gguf.size - (data_start + cursor) > 0:
        msg = f"{gguf.size - data_start - cursor} bytes follow the last tensor"
        findings.append(TRAILING.finding(msg, offset=data_start + cursor))
    return findings
