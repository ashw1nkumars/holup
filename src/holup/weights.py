"""Deep weight checks: read tensor data (local files only) and look for broken values.

Layouts come from ggml's `ggml/src/ggml-common.h` and `ggml-quants.c` at llama.cpp commit
`2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5`. Nothing is decoded value by value. Floats are
tested on the raw bytes (a float is NaN or infinite when its exponent bits are all ones), and
block-quantized tensors are tested through their half-precision scale fields only, read at the
block stride with extended slices, so every pass runs in C. Memory is bounded by CHUNK.
"""

import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

from holup.findings import Finding, Severity
from holup.ggml_types import GGML_TYPES, tensor_nbytes
from holup.gguf import GGUFFile, TensorInfo
from holup.remote import human_size
from holup.rules import weights as rules
from holup.textutil import printable

CHUNK = 262144  # bytes read at a time
SEGMENT = 1 << 20  # unit of sampling
MAX_CLASSIFIED = 64  # flagged values decoded one by one to tell NaN from infinity
MAX_PER_RULE = 20
LITTLE = sys.byteorder == "little"


def _table(test: Callable[[int], bool]) -> bytes:
    return bytes(1 if test(b) else 0 for b in range(256))


@cache
def _ones(mask: int) -> bytes:
    return _table(lambda b: b & mask == mask)


T_HI_NIBBLE = _table(lambda b: b >= 16)


@dataclass(frozen=True)
class FloatKind:
    name: str
    width: int
    exp_mask: int  # on the little-endian integer value
    mant_mask: int
    hi_mask: int  # on the top byte, necessary and, with `lo_mask`, sufficient for a full exponent
    lo_mask: int  # on the byte below it, 0 when the top byte holds the whole exponent


FLOATS: dict[int, FloatKind] = {
    0: FloatKind("F32", 4, 0x7F800000, 0x007FFFFF, 0x7F, 0x80),
    1: FloatKind("F16", 2, 0x7C00, 0x03FF, 0x7C, 0),
    28: FloatKind("F64", 8, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF, 0x7F, 0xF0),
    30: FloatKind("BF16", 2, 0x7F80, 0x007F, 0x7F, 0x80),
}


@dataclass(frozen=True)
class Layout:
    """Where the half-precision scales are in one block. `fields` are (name, byte offset)."""

    stride: int
    fields: tuple[tuple[str, int], ...]
    packed_f16: bool = False  # IQ1_M: one f16 spread over the high nibbles of four uint16s


def _d(stride: int, d: int = 0, **more: int) -> Layout:
    return Layout(stride, (("d", d), *more.items()))


QUANTS: dict[int, Layout] = {
    2: _d(18),  # Q4_0
    3: _d(20, m=2),  # Q4_1
    6: _d(22),  # Q5_0
    7: _d(24, m=2),  # Q5_1
    8: _d(34),  # Q8_0
    10: _d(84, 80, dmin=82),  # Q2_K
    11: _d(110, 108),  # Q3_K
    12: _d(144, dmin=2),  # Q4_K
    13: _d(176, dmin=2),  # Q5_K
    14: _d(210, 208),  # Q6_K
    16: _d(66),  # IQ2_XXS
    17: _d(74),  # IQ2_XS
    18: _d(98),  # IQ3_XXS
    19: _d(50),  # IQ1_S
    20: _d(18),  # IQ4_NL
    21: _d(110),  # IQ3_S
    22: _d(82),  # IQ2_S
    23: _d(136),  # IQ4_XS
    29: Layout(56, (("scale", 48),), packed_f16=True),  # IQ1_M
    34: _d(54, 52),  # TQ1_0
    35: _d(66, 64),  # TQ2_0
    41: _d(18),  # Q1_0
    42: _d(18),  # Q2_0
}

# Layout strides are cross-checked against ggml_types at import time (see tests).


@dataclass
class Tally:
    """What was seen in one tensor."""

    flagged: int = 0  # NaN or infinite values or scales
    nan_seen: bool = False
    inf_seen: bool = False
    classified: int = 0
    nonzero: bool = False
    first_unit: int | None = None
    first_field: str | None = None
    by_field: Counter[str] = field(default_factory=Counter)

    def note(self, base: int, positions: list[int], count: int, name: str, decode) -> None:
        """Record `count` flagged units, of which `positions` (the first few) can be decoded."""
        self.flagged += count
        self.by_field[name] += count
        for pos in positions[: max(0, MAX_CLASSIFIED - self.classified)]:
            self.classified += 1
            if decode(pos) == "nan":
                self.nan_seen = True
            else:
                self.inf_seen = True
        if self.first_unit is None and positions:
            self.first_unit, self.first_field = base + positions[0], name

    @property
    def maybe_nan(self) -> bool:
        return self.nan_seen or self.classified < self.flagged


def _positions(flags: bytes, limit: int = MAX_CLASSIFIED) -> list[int]:
    out: list[int] = []
    at = flags.find(1)
    while at != -1 and len(out) < limit:
        out.append(at)
        at = flags.find(1, at + 1)
    return out


def _and(a: bytes, b: bytes) -> bytes:
    n = len(a)
    return (int.from_bytes(a, "little") & int.from_bytes(b, "little")).to_bytes(n, "little")


def _scan_float(kind: FloatKind, data: bytes, base: int, tally: Tally) -> None:
    width = kind.width
    if not tally.nonzero and data.count(0) != len(data):
        tally.nonzero = True
    top = data[width - 1 :: width].translate(_ones(kind.hi_mask))
    if not top.count(1):
        return
    if kind.lo_mask:
        low = data[width - 2 :: width].translate(_ones(kind.lo_mask))
        top = _and(top, low)
    count = top.count(1)
    if not count:
        return
    flagged = _positions(top)

    def decode(i: int) -> str:
        value = int.from_bytes(data[i * width : (i + 1) * width], "little")
        return "nan" if value & kind.mant_mask else "inf"

    tally.note(base, flagged, count, kind.name, decode)


def _scan_quant(layout: Layout, data: bytes, base: int, tally: Tally) -> None:
    stride = layout.stride
    if layout.packed_f16:
        _scan_iq1m(layout, data, base, tally)
        return
    n = len(data) // stride
    for name, off in layout.fields:
        lo = data[off::stride]
        hi = data[off + 1 :: stride]
        if not tally.nonzero and (lo.count(0) != n or hi.count(0) != n):
            tally.nonzero = True
        flags = hi.translate(_ones(0x7C))
        count = flags.count(1)
        if count:
            _note_scales(tally, base, flags, count, name, lo, hi)


def _note_scales(tally: Tally, base: int, flags: bytes, count: int, name: str, lo, hi) -> None:
    positions = _positions(flags)

    def decode(i: int) -> str:
        return "nan" if (hi[i] & 0x03) or lo[i] else "inf"

    tally.note(base, positions, count, name, decode)


def _scan_iq1m(layout: Layout, data: bytes, base: int, tally: Tally) -> None:
    stride, off = layout.stride, layout.fields[0][1]
    b1, b3, b5, b7 = (data[off + k :: stride] for k in (1, 3, 5, 7))
    if not tally.nonzero and any(b.translate(T_HI_NIBBLE).count(1) for b in (b1, b3, b5, b7)):
        tally.nonzero = True
    both = _and(b5.translate(_ones(0xC0)), b7.translate(_ones(0x70)))
    count = both.count(1)
    if not count:
        return
    positions = _positions(both)

    def decode(i: int) -> str:
        bits = (b1[i] >> 4) | (b3[i] & 0xF0) | ((b5[i] >> 4) << 8) | ((b7[i] >> 4) << 12)
        return "nan" if bits & 0x03FF else "inf"

    tally.note(base, positions, count, "scale", decode)


@dataclass
class WeightStats:
    """Counts only, small enough to keep in a report."""

    tensors: int = 0
    by_values: int = 0
    by_scales: int = 0
    bytes_read: int = 0
    bytes_total: int = 0
    sample: int = 100
    skipped: Counter[str] = field(default_factory=Counter)  # type name -> tensors
    out_of_bounds: int = 0


@dataclass
class _Job:
    tensor: TensorInfo
    start: int  # absolute offset
    nbytes: int
    unit: int
    kind: FloatKind | None
    layout: Layout | None


def _segments(nbytes: int, unit: int, sample: int) -> list[tuple[int, int]]:
    """(offset, length) pieces of a tensor to read, each a whole number of units."""
    if sample >= 100 or nbytes <= 4 * SEGMENT:
        return [(0, nbytes)]
    seg = max(1, SEGMENT // unit) * unit
    count = -(-nbytes // seg)
    picked = [k for k in range(count) if (k * sample) % 100 < sample]
    if count - 1 not in picked:
        picked.append(count - 1)
    return [(k * seg, min(seg, nbytes - k * seg)) for k in picked]


def _plan(gguf: GGUFFile, size: int, stats: WeightStats) -> list[_Job]:
    jobs: list[_Job] = []
    start = gguf.data_start or 0
    for t in gguf.tensors:
        info = GGML_TYPES.get(t.ggml_type)
        kind, layout = FLOATS.get(t.ggml_type), QUANTS.get(t.ggml_type)
        nbytes = tensor_nbytes(t.ggml_type, t.dims)
        if (kind is None and layout is None) or info is None or nbytes is None:
            stats.skipped[info.name if info else f"type {t.ggml_type}"] += 1
            continue
        if nbytes == 0:
            continue
        unit = kind.width if kind else layout.stride
        if layout is not None and info.type_size != layout.stride:
            stats.skipped[info.name] += 1
            continue
        begin = start + t.offset
        if begin < start or begin + nbytes > size:
            stats.out_of_bounds += 1
            continue
        jobs.append(_Job(t, begin, nbytes, unit, kind, layout))
    return jobs


def _where(job: _Job, tally: Tally) -> tuple[str, int]:
    unit = tally.first_unit or 0
    if job.kind is not None:
        return f"value {unit}", job.start + unit * job.unit
    return f"block {unit}, field {tally.first_field}", job.start + unit * job.unit


def _tensor_findings(job: _Job, tally: Tally, sampled: bool) -> list[Finding]:
    name = printable(job.tensor.name, 200)
    type_name = GGML_TYPES[job.tensor.ggml_type].name
    out: list[Finding] = []
    part = " in the sampled part" if sampled else ""
    if tally.flagged:
        where, offset = _where(job, tally)
        both = "NaN or infinite" if tally.maybe_nan else "infinite"
        if job.kind is not None:
            msg = f"{type_name} tensor has {tally.flagged} {both} values{part} (first at {where})"
            rule = rules.NONFINITE_VALUES
        else:
            fields = ", ".join(f"{k} x {v}" for k, v in sorted(tally.by_field.items()))
            msg = (
                f"{type_name} tensor has {tally.flagged} {both} scales{part} ({fields}; "
                f"first at {where}), so the blocks they belong to decode to garbage"
            )
            rule = rules.NONFINITE_SCALES
        severity = None if tally.maybe_nan or rule is rules.NONFINITE_SCALES else Severity.MEDIUM
        out.append(rule.finding(msg, name, offset, severity))
    if not tally.nonzero:
        multi = len(job.tensor.dims) > 1
        if job.kind is not None:
            msg = f"{type_name} tensor is entirely zero{part}"
            out.append(
                rules.ZERO_TENSOR.finding(msg, name, job.start, None if multi else Severity.LOW)
            )
        else:
            msg = f"every scale of this {type_name} tensor is zero{part}, so it decodes to zero"
            out.append(
                rules.ZERO_SCALES.finding(msg, name, job.start, None if multi else Severity.LOW)
            )
    return out


def _cap(findings: list[Finding]) -> list[Finding]:
    seen: Counter[str] = Counter()
    kept: list[Finding] = []
    for f in findings:
        seen[f.rule_id] += 1
        if seen[f.rule_id] <= MAX_PER_RULE:
            kept.append(f)
        elif seen[f.rule_id] == MAX_PER_RULE + 1:
            kept.append(
                Finding(f.rule_id, f.severity, f.category, "more tensors have this finding")
            )
    return kept


def scan_weights(
    path: str,
    gguf: GGUFFile,
    sample: int = 100,
    on_progress: Callable[[int], None] | None = None,
    on_begin: Callable[[int], None] | None = None,
) -> tuple[list[Finding], WeightStats]:
    """Read the tensors of a local file and return the weight findings and counts.

    `sample` is the percentage of each large tensor to read (100 reads everything). Raises
    OSError when the file cannot be read.
    """
    stats = WeightStats(sample=sample)
    if gguf.big_endian or not LITTLE or not gguf.complete or gguf.data_start is None:
        why = (
            "the file is big-endian"
            if gguf.big_endian or not LITTLE
            else "the header could not be read in full"
        )
        return [rules.NOT_READ.finding(f"tensor data was not read: {why}")], stats
    findings: list[Finding] = []
    with open(path, "rb") as handle:
        size = handle.seek(0, 2)
        jobs = _plan(gguf, size, stats)
        plans = [_segments(j.nbytes, j.unit, sample) for j in jobs]
        stats.bytes_total = sum(j.nbytes for j in jobs)
        total = sum(n for p in plans for _, n in p)
        if on_begin is not None:
            on_begin(total)
        done = 0
        for job, pieces in zip(jobs, plans, strict=True):
            tally = Tally()
            for rel, length in pieces:
                handle.seek(job.start + rel)
                left = length
                step = max(1, CHUNK // job.unit) * job.unit
                at = rel
                while left:
                    data = handle.read(min(step, left))
                    if not data or len(data) % job.unit:
                        raise OSError(f"{path}: the file ended inside tensor {job.tensor.name!r}")
                    first = at // job.unit
                    if job.kind is not None:
                        _scan_float(job.kind, data, first, tally)
                    else:
                        _scan_quant(job.layout, data, first, tally)
                    at += len(data)
                    left -= len(data)
                    done += len(data)
                    if on_progress is not None:
                        on_progress(done)
            stats.tensors += 1
            stats.bytes_read += sum(n for _, n in pieces)
            if job.kind is not None:
                stats.by_values += 1
            else:
                stats.by_scales += 1
            findings += _tensor_findings(job, tally, sample < 100 and len(pieces) > 1)
    findings = _cap(findings)
    findings.append(rules.SUMMARY.finding(_summary(stats)))
    if stats.skipped:
        listed = ", ".join(f"{k} x {v}" for k, v in sorted(stats.skipped.items()))
        findings.append(
            rules.NOT_CHECKED.finding(
                f"{sum(stats.skipped.values())} tensors of types holup does not check were "
                f"left alone ({listed})"
            )
        )
    if stats.out_of_bounds:
        findings.append(
            rules.NOT_READ.finding(
                f"{stats.out_of_bounds} tensors reach past the end of the file and were not read"
            )
        )
    return findings, stats


def _summary(stats: WeightStats) -> str:
    mode = "all of it" if stats.sample >= 100 else f"a {stats.sample}% sample of each large tensor"
    return (
        f"checked {stats.tensors} tensors ({stats.by_values} by value, {stats.by_scales} by "
        f"scale), read {human_size(stats.bytes_read)} of {human_size(stats.bytes_total)} of "
        f"tensor data: {mode}"
    )
